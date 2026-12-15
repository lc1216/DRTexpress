# core/math_engine.py
import logging
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar, nnls
from qpsolvers import solve_qp

_LOGGER = logging.getLogger(__name__)

# KKT 相对残差的可接受上限（用于判断快速求解器是否可信）。
# 实测：变量尺度化后的 OSQP 在 6 类配置上给出 1e-5 ~ 2e-3 的相对残差，
# 且其解与"增广设计 + NNLS"的解在 r²/rms 上完全一致；取 1e-3 可让多数配置
# 免走兜底（快 5 倍），同时仍能挡住严重失准的解（旧 eigh 回退解的残差为 O(1)）。
_KKT_TOLERANCE = 1e-3

# 频段裁剪后至少需要的频点数。UI 手动裁剪与引擎（模板/批处理）共用同一下限，
# 避免两处阈值各自漂移（原先 UI 用 10、引擎用 5，且引擎在点数不足时会静默忽略裁剪）。
MIN_FREQ_POINTS = 10

def generate_tau_grid(freq, density_per_dec, tau_ext):
    omega = 2 * np.pi * freq
    tau_min = (1.0 / np.max(omega)) / tau_ext
    tau_max = (1.0 / np.min(omega)) * tau_ext
    
    N_tau = max(int(density_per_dec * np.log10(tau_max / tau_min)), 100)
    tau_vec = np.logspace(np.log10(tau_min), np.log10(tau_max), N_tau)
    d_ln_tau = np.log(tau_vec[1]) - np.log(tau_vec[0])
    return tau_vec, d_ln_tau, N_tau

def get_rbf_kernel(r, basis_type='Gaussian', epsilon=1.0):
    abs_r = np.abs(r)
    if basis_type == 'Gaussian':
        return np.exp(-(epsilon * abs_r)**2)
    elif basis_type == 'C2 Matern':
        return (1.0 + epsilon * abs_r) * np.exp(-epsilon * abs_r)
    elif basis_type == 'C4 Matern':
        return (1.0 + epsilon * abs_r + (epsilon * abs_r)**2 / 3.0) * np.exp(-epsilon * abs_r)
    elif basis_type == 'Piecewise Linear':
        return np.maximum(0.0, 1.0 - epsilon * abs_r)
    elif basis_type == 'B-Splines':
        u = epsilon * abs_r
        res = np.zeros_like(u)
        mask1 = u < 1.0
        mask2 = (u >= 1.0) & (u < 2.0)
        res[mask1] = (2.0 / 3.0) - u[mask1]**2 + 0.5 * u[mask1]**3
        res[mask2] = (1.0 / 6.0) * (2.0 - u[mask2])**3
        return res
    else:
        return np.exp(-(epsilon * abs_r)**2)

def build_basis_matrix(tau_vec, basis_type='Gaussian', rbf_shape='FWHM Coefficient', rbf_val=2.0):
    """基函数算子 Φ（γ = Φ·θ）与网格步长 dlnτ。

    这是基函数框架下唯一的一处构造：映射矩阵、罚项变换与 γ 回变换都用它，
    避免"三处各自算一遍 Φ"的漂移。
    """
    log_tau = np.log(tau_vec)
    d_tau = float(log_tau[1] - log_tau[0])
    fwhm = max(rbf_val * d_tau, 1e-5) if rbf_shape == 'FWHM Coefficient' else max(rbf_val, 1e-4)
    epsilon = 2.0 * np.sqrt(np.log(2.0)) / fwhm
    log_tau_diff = log_tau[:, None] - log_tau[None, :]
    return get_rbf_kernel(log_tau_diff, basis_type=basis_type, epsilon=epsilon), d_tau


def build_A_matrix(omega, tau_vec, d_ln_tau, use_L, use_C, use_diff=False, tau_diff=10.0,
                   use_rbf=False, basis_type='Gaussian', rbf_shape='FWHM Coefficient', rbf_val=2.0):
    Tau_mat, Omega_mat = np.meshgrid(tau_vec, omega)
    WT = Omega_mat * Tau_mat
    
    if use_rbf and len(tau_vec) > 1:
        Phi, d_tau = build_basis_matrix(tau_vec, basis_type, rbf_shape, rbf_val)
        A_re_raw = (1.0 / (1.0 + WT**2)) * d_tau
        A_im_raw = (-WT / (1.0 + WT**2)) * d_tau
        A_re_drt = A_re_raw @ Phi
        A_im_drt = A_im_raw @ Phi
    else:
        A_re_drt = (1.0 / (1.0 + WT**2)) * d_ln_tau
        A_im_drt = (-WT / (1.0 + WT**2)) * d_ln_tau
    
    A_re_base = np.ones((len(omega), 1))
    A_im_base = np.zeros((len(omega), 1))
    scales = [1.0]

    if use_L:
        scale_L = 1.0 / np.max(omega) if np.max(omega) > 0 else 1e-6
        scales.append(scale_L)
        A_re_base = np.column_stack([A_re_base, np.zeros(len(omega))])
        A_im_base = np.column_stack([A_im_base, omega * scale_L])
        
    if use_C:
        scale_C = np.min(omega) if np.min(omega) > 0 else 1.0
        scales.append(scale_C)
        A_re_base = np.column_stack([A_re_base, np.zeros(len(omega))])
        A_im_base = np.column_stack([A_im_base, (-1.0 / omega) * scale_C])

    # 显式有限层扩散 (Finite-Length Warburg) 模型基底: Z_diff = R_diff * tanh(sqrt(j*w*tau_D)) / sqrt(j*w*tau_D)
    if use_diff:
        s = np.sqrt(1j * omega * tau_diff)
        s_safe = np.where(np.abs(s) < 1e-8, 1e-8, s)
        # tanh(s)/s 在 |Re s| 很大时会让 exp 溢出（实测 RuntimeWarning: overflow in tanh）。
        # 按解析极限分支，既避免溢出又与公式等价：s→0 用 1−s²/3；Re s 大用 1/s；其余直算。
        z_flw = np.empty_like(s_safe, dtype=complex)
        tiny = np.abs(s_safe) < 1e-6
        huge = np.real(s_safe) > 20.0
        middle = ~(tiny | huge)
        z_flw[tiny] = 1.0 - s_safe[tiny] ** 2 / 3.0
        z_flw[huge] = 1.0 / s_safe[huge]
        z_flw[middle] = np.tanh(s_safe[middle]) / s_safe[middle]
        A_re_base = np.column_stack([A_re_base, np.real(z_flw)])
        A_im_base = np.column_stack([A_im_base, np.imag(z_flw)])
        scales.append(1.0)
        
    A_re = np.hstack([A_re_base, A_re_drt])
    A_im = np.hstack([A_im_base, A_im_drt])
    return A_re, A_im, A_re_base.shape[1], np.array(scales)


def base_column_names(use_L, use_C, use_diff=False):
    """与 `build_A_matrix` 追加基块的顺序**严格一致**的列名列表。

    列按条件追加（不是固定前缀）：只有 use_L 时才有 L0、只有 use_C 时才有 C0。
    早先调用方用 `("R_inf","L0","C0","diff")[:n]` 截前缀当列名，
    一旦 L0 关闭而 C0/diff 打开，列名就整体错位（C0 被当成 L0、diff 被当成 C0，
    Re Data 下还会把扩散列整列丢掉）。这里把顺序的唯一来源放在本函数里。
    """
    names = ["R_inf"]
    if use_L:
        names.append("L0")
    if use_C:
        names.append("C0")
    if use_diff:
        names.append("diff")
    return names

def calc_gcv(lam_opt, A, b, L_sq, n_base, Nd):
    lam = 10**lam_opt
    Hr = A.T @ A + lam * L_sq
    if n_base > 0:
        Hr[0:n_base, 0:n_base] += 1e-6 * np.eye(n_base)
    Hr = (Hr + Hr.T) / 2.0 + 1e-11 * np.max(np.diag(Hr)) * np.eye(Hr.shape[0])
    
    try:
        iH = np.linalg.solve(Hr, A.T)
        residual_sq = np.linalg.norm(A @ (iH @ b) - b)**2
        trace_val = max(Nd - np.sum(A * iH.T), 1e-5)
        return residual_sq / (trace_val**2)
    except Exception:
        return 1e12

def auto_find_lambda(A, b, L_sq, n_base, Nd, gcv_lb):
    res = minimize_scalar(calc_gcv, bounds=(gcv_lb, 1.5), args=(A, b, L_sq, n_base, Nd), method='bounded')
    return 10**res.x

def solve_nonneg_qp(A, b, penalty, lam, n_base, l1_shift=None, ridge=1e-7):
    """求解带正则化的非负最小二乘：

        min  ||A x - b||² + lam · xᵀ·penalty·x + l1_shiftᵀ·x     s.t.  x >= 0

    调用方只需给出物理层面的零件（映射矩阵、数据、罚矩阵、λ），数值稳定性由这里负责：

    1. 先用 OSQP 求解**变量尺度化后**的问题（快）；
    2. 用 KKT 残差校验（边界变量梯度非负、自由变量梯度为零）；
    3. 校验不过则回退到「增广设计 + NNLS」——把 λ·penalty 写成额外行，
       再用最小二乘求线性项，不经过 eigh/伪逆，因此在 cond(H) ~ 1e11 时依然精确。

    背景：旧实现直接用 OSQP 默认容差，失败后走 `eigh(H)` 并把小特征值 clip 到 1e-12，
    在病态问题上会给出拟合残差比最优解大 4 个数量级的结果（实测 88 Ω vs 0.11 Ω）。
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = A.shape[1]
    if n == 0:
        return np.zeros(0)

    H = A.T @ A + lam * penalty
    H = (H + H.T) / 2.0
    if n_base > 0:
        H[0:n_base, 0:n_base] += ridge * np.eye(n_base)
    f = -2.0 * (A.T @ b)
    if l1_shift is not None:
        f = f + np.asarray(l1_shift, dtype=float)

    # 目标函数是 xᵀHx + fᵀx；OSQP 与 KKT 用标准形式 0.5·xᵀPx + fᵀx，故 P = 2H。
    # 必须传 2H：漏掉因子 2 会让求解器去解另一个问题（半个二次项），
    # 而那个解仍满足它自己问题的 KKT 条件，因此自检发现不了。
    P = 2.0 * H
    candidate = _osqp_solution(P, f)
    if candidate is None:
        candidate = _nnls_via_augmented_design(A, b, penalty, lam, f, n_base=n_base, ridge=ridge)
    elif _kkt_violation(P, f, candidate) > _KKT_TOLERANCE:
        _warn_osqp_fallback("KKT 残差超过容差")
        candidate = _nnls_via_augmented_design(A, b, penalty, lam, f, n_base=n_base, ridge=ridge)
    return _clip_non_negative(candidate)


def _osqp_solution(P, f):
    """变量尺度化后交给 OSQP；失败返回 None。P 为二次项矩阵（0.5·xᵀPx + fᵀx）。"""
    n = P.shape[0]
    scale = np.sqrt(np.maximum(np.diag(P), 1e-300))
    inv_scale = 1.0 / scale
    P_scaled = P * np.outer(inv_scale, inv_scale)
    try:
        # qpsolvers 内部调用 osqp 时没传 raise_error，于是每次求解都刷两行
        # PendingDeprecationWarning。与我们无关，而且我们已经自己检查 result.info，
        # 所以在这一处调用内抑制它，保持控制台干净。
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=PendingDeprecationWarning, module="osqp"
            )
            y = solve_qp(
                P=sp.csc_matrix(P_scaled), q=f * inv_scale,
                G=None, h=None, A=None, b=None, lb=np.zeros(n),
                solver="osqp", eps_abs=1e-9, eps_rel=1e-9, max_iter=100000,
            )
    except Exception:
        _warn_osqp_fallback("调用 OSQP 失败")
        return None
    if y is None:
        _warn_osqp_fallback("OSQP 返回 None")
        return None
    return y * inv_scale


def _kkt_violation(H, f, x) -> float:
    """非负二次规划的一阶最优性残差（相对量纲）。

    边界变量（x≈0）要求梯度 >= 0；自由变量要求梯度 ≈ 0。
    """
    grad = H @ x + f
    at_bound = x <= 1e-12
    bound_violation = float(np.max(np.maximum(-grad[at_bound], 0.0))) if at_bound.any() else 0.0
    free_violation = float(np.max(np.abs(grad[~at_bound]))) if (~at_bound).any() else 0.0
    scale = max(1.0, float(np.max(np.abs(f))) if f.size else 1.0)
    return max(bound_violation, free_violation) / scale


def _nnls_via_augmented_design(A, b, penalty, lam, f, n_base=0, ridge=1e-7):
    """把罚项写成额外行后用 NNLS 求解（对病态问题数值稳定）。

    designᵀ·design 恰好等于 solve_nonneg_qp 里的 H（含 ridge），
    线性项通过解 designᵀ·d = -f/2 折叠到数据向量上。
    """
    n = A.shape[1]
    diag = np.abs(np.diag(penalty)) if n else np.zeros(0)
    jitter = 1e-12 * max(1.0, float(np.max(diag))) if n else 0.0
    chol = np.linalg.cholesky(penalty + jitter * np.eye(n))

    blocks = [A, np.sqrt(lam) * chol.T]
    if n_base > 0 and ridge > 0:
        selector = np.zeros((n_base, n))
        selector[np.arange(n_base), np.arange(n_base)] = np.sqrt(ridge)
        blocks.append(selector)
    design = np.vstack(blocks)

    data = np.linalg.lstsq(design.T, -f / 2.0, rcond=None)[0]
    x_opt, _ = nnls(design, data)
    return x_opt


_WARNED_NON_NEGATIVE = False
_WARNED_OSQP_FALLBACK = False


def _warn_osqp_fallback(reason: str) -> None:
    """OSQP 快速路径不可用时只提示一次（每个进程），避免每次反演都刷日志。"""
    global _WARNED_OSQP_FALLBACK
    if _WARNED_OSQP_FALLBACK:
        return
    _WARNED_OSQP_FALLBACK = True
    _LOGGER.warning(
        "OSQP 快速路径不可用或未通过 KKT 校验（%s），已回退到 NNLS 求解；"
        "结果仍可用，但反演会更慢。请检查 osqp 是否正确安装。", reason)


def _clip_non_negative(x, tol=1e-9):
    """把求解器容差造成的微小负值截断为 0。

    只对**显著**负值告警（相对该向量的量级 > 1e-4），并且每个进程只报一次 ——
    之前对每个反演都打印一行 min=-1e-8 级别的提示，把控制台刷得没法看，
    而那些值本来就在求解器容差内、截断是完全正常的。
    """
    global _WARNED_NON_NEGATIVE
    if x.size == 0:
        return x
    min_val = float(np.min(x))
    scale = max(float(np.max(np.abs(x))), 1e-300)
    significant = min_val < -max(tol, 1e-4 * scale)
    if significant and not _WARNED_NON_NEGATIVE:
        _WARNED_NON_NEGATIVE = True
        _LOGGER.warning(
            "二次规划结果含显著负值 (min=%.3e，量级 %.3e)，已按非负约束截断为 0；"
            "这通常意味着频段/正则化让问题变得病态，值得检查。", min_val, scale
        )
    return np.maximum(x, 0.0)

def batch_multi_pseudo_voigt(x, *params):
    y = np.zeros_like(x)
    for i in range(0, len(params), 4):
        amp, mu, sigma, eta = params[i:i+4]
        sigma = max(sigma, 1e-4)
        gauss = np.exp(-((x - mu)**2) / (2.0 * sigma**2))
        lorentz = 1.0 / (1.0 + ((x - mu) / sigma)**2)
        y += amp * ((1.0 - eta) * gauss + eta * lorentz)
    return y
