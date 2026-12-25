# core/inversion.py
"""唯一反演引擎：单谱与批量都只经由 `invert()`。

调用方必须知道的事实：

* `invert(freq, z_exp, config)` 是纯函数：不碰 UI、不写文件、可在线程里跑。
* 频率顺序任意；内部统一按**降序**（高频→低频）组织矩阵，结果里的 `freq` 即实际参与拟合的降序频率。
* `config.f_min / f_max` 是硬约束：裁剪后频点少于 `MIN_FREQ_POINTS` 会抛 `ValueError`，
  绝不静默改用全频段；实际用了多少点由 `n_points_used / n_points_dropped` 如实回报。
* γ 恒为非负（求解器容差造成的负值已截断）；`gamma_lower/upper` 仅在选择置信区间方法时非 None。
* 配置非法会抛 `ConfigError`（继承自 `ValueError`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.linear_model import ARDRegression

import core.evidence as ev
import core.math_engine as eng
from core.config import DRTConfig

# 基块列名由 engine.base_column_names 统一生成（列按条件追加，不能截固定前缀）
# GCV 搜索下界（按数据源区分，沿用既有标定）
_GCV_LOWER_BOUND = {
    "Combined Re-Im Data": -6,
    "Re Data": -4,
    "Im Data": -5,
}
_CI_BOOTSTRAP_ROUNDS = 15
_POSTERIOR_DRAWS = 2000
_HUBER_ITERATIONS = 5
# 固定随机种子：可信区间属于报告级结果，必须可复现（不随运行次数变化）
_CI_SEED = 20240501
# TV 正则化用 IRLS 迭代：把 |D1·γ| 的 L1 罚逐次线性化为加权二次罚
_TV_IRLS_ITERATIONS = 8


@dataclass
class DRTResult:
    """一次反演的全部产出（数值 + 诊断 + 分峰追踪）。"""

    freq: np.ndarray
    tau: np.ndarray
    gamma: np.ndarray
    z_fit: np.ndarray
    R_inf: float
    L_0: float
    C_inv: float
    R_diff: float
    lam: float
    n_points_used: int
    n_points_dropped: int
    gamma_lower: Optional[np.ndarray] = None
    gamma_upper: Optional[np.ndarray] = None
    coefficients: Optional[np.ndarray] = None  # 求解出的原始系数（基函数框架下 γ = Φθ）
    peaks: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    # 参与拟合的实测阻抗。派生分析（如电容谱 C* = 1/(jω(Z−R_s))）需要它，
    # 否则调用方得另行传数据，结果对象就不自洽了。
    z_exp: Optional[np.ndarray] = None

    @property
    def C_0(self) -> float:
        """串联电容（F）；引擎内部拟合的是 1/C，这里换算回物理量。"""
        return (1.0 / self.C_inv) if self.C_inv > 1e-12 else 0.0

    def peak_area(self, index: int) -> float:
        """第 index 个追踪峰的面积阻抗（Ω），即 ∫γ dlnτ。"""
        return float(self.peaks.get(f"R_Peak_{index + 1}", 0.0))


def invert(freq, z_exp, config: DRTConfig) -> DRTResult:
    """对单条 EIS 谱做 DRT 反演。"""
    config.require_valid()

    freq = np.asarray(freq, dtype=float)
    z_exp = np.asarray(z_exp, dtype=complex)
    if freq.size != z_exp.size:
        raise ValueError(f"频率与阻抗长度不一致：{freq.size} vs {z_exp.size}")
    # 有限性与正值检查：NaN/0/负频率进入 generate_tau_grid 会炸成 OverflowError，
    # 阻抗含 NaN 会在求解器里变成 LinAlgError，报错点离用户输入太远
    if not np.all(np.isfinite(freq)):
        raise ValueError("频率含非有限值（NaN/Inf），无法反演。")
    if np.any(freq <= 0):
        raise ValueError("频率存在非正值（<= 0 Hz），无法反演。")
    if not np.all(np.isfinite(z_exp)):
        raise ValueError("阻抗含非有限值（NaN/Inf），无法反演。")
    if freq.size < eng.MIN_FREQ_POINTS:
        raise ValueError(
            f"有效频点仅 {freq.size} 个，少于下限 {eng.MIN_FREQ_POINTS} 个，无法反演。"
        )

    # ---------------------------------------------------------- 频段裁剪
    n_points_total = int(freq.size)
    mask = (freq >= config.f_min) & (freq <= config.f_max)
    n_points_used = int(np.sum(mask))
    if n_points_used < n_points_total:
        if n_points_used < eng.MIN_FREQ_POINTS:
            raise ValueError(
                f"频段裁剪后仅剩 {n_points_used} 个频点，少于下限 {eng.MIN_FREQ_POINTS} 个"
                f"（f_min={config.f_min:g} Hz, f_max={config.f_max:g} Hz，原始 {n_points_total} 点）。"
                f"请放宽频段或检查数据频率范围。"
            )
        freq = freq[mask]
        z_exp = z_exp[mask]
    n_points_dropped = n_points_total - n_points_used

    # 任意顺序都统一成降序（高频→低频）；早先只比较首尾两个元素，
    # 乱序数组不会被排序，下游（Im Data 的 R_inf 反推、绘图、稳健性）会取错点
    order = np.argsort(freq)[::-1]
    freq, z_exp = freq[order], z_exp[order]

    omega = 2.0 * np.pi * freq
    M = int(freq.size)

    # ------------------------------------------------- 网格、映射矩阵、罚矩阵
    tau_vec, d_ln_tau, N_tau = eng.generate_tau_grid(freq, config.density, config.tau_ext)
    use_rbf = config.framework == "Basis Functions"
    A_re_full, A_im_full, n_base_full, scales = eng.build_A_matrix(
        omega, tau_vec, d_ln_tau, config.use_L0, config.use_C0,
        use_diff=config.use_diff, tau_diff=config.tau_diff,
        use_rbf=use_rbf, basis_type=config.basis_type,
        rbf_shape=config.rbf_shape, rbf_val=config.rbf_val,
    )

    base_names = eng.base_column_names(config.use_L0, config.use_C0, config.use_diff)
    if len(base_names) != n_base_full:
        raise ValueError(
            f"基块列名数量（{len(base_names)}）与 build_A_matrix 实际生成的列数（{n_base_full}）不一致"
        )
    base_cols, base_scales = _select_base_columns(base_names, scales, config.data_used)
    n_base = len(base_cols)

    # 基函数框架：未知量是权重 θ，物理分布 γ = Φ·θ。
    # 罚项必须作用在 γ 上（ΦᵀLΦ），返回给调用方的也必须是 γ 本身。
    phi = None
    if use_rbf:
        phi, _ = eng.build_basis_matrix(
            tau_vec, config.basis_type, config.rbf_shape, config.rbf_val
        )

    def drt_penalty(weights=None):
        penalty = _build_drt_penalty(N_tau, config, tv_weights=weights)
        return penalty if phi is None else phi.T @ penalty @ phi

    L_penalty_final = np.zeros((n_base + N_tau, n_base + N_tau))
    L_penalty_final[n_base:, n_base:] = drt_penalty()

    A, b, Nd, gcv_lb = _assemble_system(
        A_re_full, A_im_full, n_base_full, base_cols, z_exp, config.data_used
    )

    # ------------------------------------------------------------- 超参数 λ
    reg = None
    scale_z = 1.0
    # 只有非 ARD 分支会写 l1_shift；ARD 分支也必须在后面 Huber / 置信区间调用前有定义
    l1_shift = None
    tv_iterations_run = 0
    ard_path = (config.mode == "Bayesian DRT"
                and config.bayes_method == "ARD Regression (Sklearn)")
    if ard_path:
        lam_opt = (
            eng.auto_find_lambda(A, b, L_penalty_final, n_base, Nd, gcv_lb)
            if config.use_gcv
            else config.lam_manual
        )
        chol = np.linalg.cholesky(
            L_penalty_final + 1e-8 * np.eye(L_penalty_final.shape[0])
        )
        A_aug = np.vstack([A, np.sqrt(lam_opt) * chol.T])
        b_aug = np.concatenate([b, np.zeros(L_penalty_final.shape[0])])
        scale_z = float(np.max(np.abs(b_aug))) or 1.0

        reg = ARDRegression(
            fit_intercept=False, compute_score=True,
            max_iter=config.ard_max_iter, tol=config.ard_tol,
            threshold_lambda=10000.0,
        )
        reg.fit(A_aug, b_aug / scale_z)
        mu = np.clip(reg.coef_, 0, None) * scale_z
    else:
        lam_opt = (
            eng.auto_find_lambda(A, b, L_penalty_final, n_base, Nd, gcv_lb)
            if config.use_gcv
            else config.lam_manual
        )
        if config.reg_kernel == "Elastic Net" and config.sparsity_alpha > 0:
            l1_shift = np.zeros(n_base + N_tau)
            l1_shift[n_base:] = config.sparsity_alpha * lam_opt

        # TV 正则化：IRLS 把 |D1·γ| 的 L1 罚逐次线性化为加权二次罚。
        # λ 仍由初始（未加权）罚矩阵的 GCV 选定，避免每轮重算 GCV。
        iterations = _TV_IRLS_ITERATIONS if config.reg_kernel == "TV Regularization" else 1
        tv_iterations_run = _TV_IRLS_ITERATIONS if iterations > 1 else 0
        weights = None
        for _ in range(iterations):
            L_penalty_final = np.zeros((n_base + N_tau, n_base + N_tau))
            L_penalty_final[n_base:, n_base:] = drt_penalty(weights)
            mu = eng.solve_nonneg_qp(A, b, L_penalty_final, lam_opt, n_base, l1_shift)
            if iterations == 1:
                break
            weights = _tv_weights(_gamma_of(mu[n_base:], phi))

    # 稳健加权：对坏频点降权后重解（opt-in；λ 与罚矩阵沿用上面的结果）
    robust_weights = None
    robust_iterations = 0
    if getattr(config, "noise_model", "Gaussian") == "Huber (robust)":
        mu, robust_weights, robust_iterations = huber_irls(
            A, b, L_penalty_final, lam_opt, n_base, mu, config.huber_k, l1_shift
        )
        gamma = _gamma_of(mu[n_base:], phi)

    gamma = _gamma_of(mu[n_base:], phi)

    # --------------------------------------------------- 物理量与置信区间
    expanded = _expand_full(mu, base_cols, n_base_full, N_tau)
    physical = {
        base_names[col]: float(mu[pos] * base_scales[pos])
        for pos, col in enumerate(base_cols)
    }

    if "R_inf" in physical:
        R_inf = physical["R_inf"]
    else:
        # 仅虚部数据里 R_inf 与频率无关、不可辨识：由高频实部扣除已拟合项后反推
        fitted_real = float(np.real(A_re_full[0, :] @ expanded))
        R_inf = max(float(np.real(z_exp[0]) - fitted_real), 0.0)

    L_0 = physical.get("L0", 0.0)
    C_inv = physical.get("C0", 0.0)
    R_diff = physical.get("diff", 0.0)

    if "R_inf" not in physical:
        expanded[0] = R_inf
    z_fit = (A_re_full @ expanded) + 1j * (A_im_full @ expanded)

    gamma_lower, gamma_upper, ci_info = _confidence_bounds(
        config, A, b, mu, n_base, N_tau, gamma, L_penalty_final, lam_opt, reg, scale_z, l1_shift, phi
    )
    peaks = _track_peaks(config, tau_vec, gamma, d_ln_tau)

    residual = z_exp - z_fit
    diagnostics = {
        "residual_rms": float(np.sqrt(np.mean(np.abs(residual) ** 2))),
        "r2": _r_squared(z_exp, residual),
        "lambda": float(lam_opt),
        # 基函数框架下 γ = Φθ，弹性网的 L1 项无法在 θ 空间等价表示，这里如实记录
        "elastic_net_l1_applied": (l1_shift is not None) and phi is None,
        # ARD 分支没有 TV-IRLS 循环，诊断必须按**实际执行**的分支填写
        "tv_irls_iterations": tv_iterations_run,
        "ard_path": bool(ard_path),
        "noise_model": getattr(config, "noise_model", "Gaussian"),
    }
    if robust_weights is not None:
        diagnostics["robust_weights"] = robust_weights
        diagnostics["robust_iterations"] = int(robust_iterations)
        diagnostics["robust_weights_min"] = float(np.min(robust_weights))
        diagnostics["n_downweighted"] = int(np.sum(robust_weights < 0.5))
    diagnostics.update(ci_info)

    return DRTResult(
        freq=freq, tau=tau_vec, gamma=gamma, z_fit=z_fit, z_exp=z_exp,
        R_inf=float(R_inf), L_0=float(L_0), C_inv=float(C_inv), R_diff=float(R_diff),
        lam=float(lam_opt), n_points_used=n_points_used, n_points_dropped=n_points_dropped,
        gamma_lower=gamma_lower, gamma_upper=gamma_upper,
        coefficients=mu[n_base:],
        peaks=peaks, diagnostics=diagnostics,
    )


# ------------------------------------------------------------------ 内部实现
def _select_base_columns(base_names, scales, data_used):
    """挑出对当前数据源真正有贡献的基列（全零列会让自由度过高、条件数变差）。"""
    if data_used == "Re Data":
        keep = [n for n in ("R_inf", "diff") if n in base_names]
    elif data_used == "Im Data":
        keep = [n for n in ("L0", "C0", "diff") if n in base_names]
    else:
        keep = list(base_names)
    cols = [base_names.index(name) for name in keep]
    return cols, np.asarray(scales, dtype=float)[cols]


def _expand_full(mu, base_cols, n_base_full, N_tau):
    """把「选定基列 + γ」的系数向量摊回完整基块布局。"""
    full = np.zeros(n_base_full)
    for pos, col in enumerate(base_cols):
        full[col] = mu[pos]
    return np.concatenate([full, mu[len(base_cols):]])


def _gamma_of(coefficients, phi):
    """把求解出的权重换算成物理分布 γ；离散网格下两者相同。"""
    return coefficients if phi is None else phi @ coefficients


def _tv_weights(gamma, floor_ratio=1e-3):
    """IRLS 权重：|Δγ| 越小权重越大，从而逼近 L1（全变分）罚。"""
    diff = np.abs(np.diff(np.asarray(gamma, dtype=float)))
    scale = max(float(np.max(diff)) if diff.size else 0.0, 1e-30)
    weights = 1.0 / np.maximum(diff / scale, floor_ratio)
    return np.concatenate([weights, [weights[-1] if weights.size else 1.0]])


def _build_drt_penalty(N_tau, config: DRTConfig, tv_weights=None):
    L_core = np.zeros((N_tau, N_tau))
    if config.deriv_order == "1st-order":
        for i in range(N_tau - 1):
            L_core[i, i] = -1.0
            L_core[i, i + 1] = 1.0
    else:
        for i in range(1, N_tau - 1):
            L_core[i, i - 1] = 1.0
            L_core[i, i] = -2.0
            L_core[i, i + 1] = 1.0
        L_core[0, 0] = -1.0
        L_core[0, 1] = 1.0
        L_core[-1, -1] = 1.0
        L_core[-1, -2] = -1.0

    if config.use_edge:
        edge_points = max(1, int(N_tau * 0.05))
        for i in range(edge_points):
            weight = 10.0 * ((edge_points - i) / edge_points) ** 2
            L_core[i, i] += weight
            L_core[N_tau - 1 - i, N_tau - 1 - i] += weight

    L2_penalty = L_core.T @ L_core
    L_tv_core = np.zeros((N_tau, N_tau))
    for i in range(N_tau - 1):
        L_tv_core[i, i] = -1.0
        L_tv_core[i, i + 1] = 1.0

    if tv_weights is None:
        L_tv_penalty = L_tv_core.T @ L_tv_core
    else:
        weights = np.asarray(tv_weights, dtype=float).reshape(-1, 1)
        L_tv_penalty = L_tv_core.T @ (weights * L_tv_core)

    if config.reg_kernel == "TV Regularization":
        return (1.0 - config.sparsity_alpha) * L2_penalty + config.sparsity_alpha * L_tv_penalty
    if config.reg_kernel == "Elastic Net":
        return (1.0 - config.sparsity_alpha) * L2_penalty
    return L2_penalty


def _assemble_system(A_re_full, A_im_full, n_base_full, base_cols, z_exp, data_used):
    re_base = A_re_full[:, base_cols]
    im_base = A_im_full[:, base_cols]
    re_drt = A_re_full[:, n_base_full:]
    im_drt = A_im_full[:, n_base_full:]
    M = len(z_exp)

    if data_used == "Re Data":
        return np.hstack([re_base, re_drt]), np.real(z_exp), M, _GCV_LOWER_BOUND["Re Data"]
    if data_used == "Im Data":
        return np.hstack([im_base, im_drt]), np.imag(z_exp), M, _GCV_LOWER_BOUND["Im Data"]
    A = np.vstack([np.hstack([re_base, re_drt]), np.hstack([im_base, im_drt])])
    b = np.concatenate([np.real(z_exp), np.imag(z_exp)])
    return A, b, 2 * M, _GCV_LOWER_BOUND["Combined Re-Im Data"]


def _posterior_covariance(H_full, sigma_sq):
    """后验协方差 Sigma = sigma^2 * H^-1（对称化；奇异时退化为伪逆）。"""
    try:
        cov = sigma_sq * np.linalg.inv(H_full)
    except np.linalg.LinAlgError:
        cov = sigma_sq * np.linalg.pinv(H_full)
    return (cov + cov.T) / 2.0


def _posterior_percentiles(mu, cov, n_base, phi, gamma):
    """从后验抽样并返回 2.5% / 97.5% 分位数（截断到非负）。"""
    size = len(mu)
    try:
        chol = np.linalg.cholesky(cov + 1e-12 * np.eye(size))
    except np.linalg.LinAlgError:
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        chol = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0.0)))

    rng = np.random.default_rng(_CI_SEED)
    draws = mu[:, None] + chol @ rng.standard_normal((size, _POSTERIOR_DRAWS))
    draws = np.clip(draws, 0.0, None)
    gamma_draws = draws[n_base:] if phi is None else phi @ draws[n_base:]
    return (np.percentile(gamma_draws, 2.5, axis=1),
            np.percentile(gamma_draws, 97.5, axis=1))


def _median_band(lower, upper, gamma, top=20):
    """显著点上的带宽中位数（用于量化"λ 的不确定性带来多少加宽"）。"""
    width = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    index = np.argsort(gamma)[-min(int(top), gamma.size):]
    return float(np.median(width[index]))


def huber_irls(A, b, penalty, lam, n_base, mu_initial, k=1.345, l1_shift=None,
               iterations=_HUBER_ITERATIONS):
    """Huber 稳健加权（IRLS）：给残差大的数据点降权后重解。

    权重 `w_i = 1（|r_i| ≤ k·s）` 否则 `k·s/|r_i|`，尺度 `s = 1.4826·MAD(r)`
    （中位绝对偏差，对离群点稳健）。λ 仍取初始 GCV 的结果，不每轮重算 —— 与 TV-IRLS 的处理一致。

    返回 `(mu, weights, iterations_used)`，权重形状与数据行数一致（Re/Im 拼接后）。
    """
    mu = np.asarray(mu_initial, dtype=float)
    weights = np.ones(len(b), dtype=float)
    used = 0
    for _ in range(int(iterations)):
        residual = b - A @ mu
        scale = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        if not np.isfinite(scale) or scale <= 0:
            break
        ratio = np.abs(residual) / (float(k) * scale)
        new_weights = np.where(ratio <= 1.0, 1.0, 1.0 / np.maximum(ratio, 1e-12))
        used += 1
        converged = np.allclose(new_weights, weights, rtol=1e-6, atol=1e-9)
        weights = new_weights
        if converged:
            break
        root = np.sqrt(weights)
        try:
            mu = eng.solve_nonneg_qp(A * root[:, None], b * root, penalty, lam, n_base, l1_shift)
        except Exception:
            break
    return mu, weights, used


def corrected_noise_variance(A, b, penalty, n_base, lam_opt, residual):
    """带**有效自由度**校正的噪声方差估计（所有以 σ² 为尺度的区间路径共用）。

    朴素估计 `RSS/max(N − n_params, 1)` 在 DRT 这种**欠定**系统上会失效：本平台典型情况
    N≈90 而 n_params≈260，分母被钳到 1，实测给出 `σ²=12.23` 而真实噪声方差约 `0.25`。
    任何宽度 ∝ √σ² 的区间都会被放大约 `√63 ≈ 7.9` 倍 —— 实测 `Bayesian Covariance`
    中位带宽 673，而 wild bootstrap（完全不依赖 σ²）只有 14，差 48 倍就是由此而来。

    校正做法是标准形式 `σ² = RSS / max(N − tr(AᵀA·H⁻¹), 1)`，其中有效自由度
    `tr(AᵀA·H⁻¹)` 正是 GCV 里已经在算的那个量（`calc_gcv` 的 `trace_val`）。
    返回 `(sigma_sq, effective_dof)`；无法估计时 sigma_sq 返回 nan 由调用方处理。
    """
    H = A.T @ A + float(lam_opt) * penalty
    if n_base > 0:
        H[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
    H = (H + H.T) / 2.0
    try:
        iH = np.linalg.solve(H, A.T)
        effective_dof = float(np.sum(A * iH.T))
    except np.linalg.LinAlgError:
        effective_dof = float(A.shape[0])

    dof = max(float(len(b)) - effective_dof, 1.0)
    residual_rss = float(np.sum(np.asarray(residual, dtype=float) ** 2))
    scale = float(np.mean(np.asarray(b, dtype=float) ** 2)) if len(b) else 1.0
    sigma_sq = max(residual_rss / dof, 1e-12 * max(scale, 1e-300))
    if not np.isfinite(sigma_sq) or sigma_sq <= 0:
        sigma_sq = float("nan")
    return sigma_sq, effective_dof


def _marginalized_lambda_bounds(A, b, penalty, n_base, gamma, phi, lam_opt, mu,
                                sigma_sq, sigma_sq_raw, effective_dof):
    """λ 边缘化可信区间：把"λ 也是估出来的"算进去。

    做法：在 λ 网格上算证据 → 得到 λ 的后验权重 → 把各 λ 的条件高斯后验按权重混合 → 取分位数。

    参数化：本函数用标准贝叶斯形式 `H(λ) = AᵀA/σ² + λL`，所以网格中心是 `lam_opt/σ²`
    （求解器与 GCV 用的是 `AᵀA + λL`）。诊断里回报的 λ 已换算回求解器单位，便于与 `result.lam` 对比。

    噪声方差由 `corrected_noise_variance` 统一提供 —— 这一点必须先做对，
    否则证据会整体偏向过度正则、区间包不住解（实测踩过）。

    代价：需要 K 次（默认 25）260×260 的后验分解，实测约 +0.1 秒。
    """
    if not np.isfinite(lam_opt) or lam_opt <= 0:
        return None, None, {"ci_source": "marginalized lambda (skipped: invalid lambda)"}
    if not np.isfinite(sigma_sq) or sigma_sq <= 0:
        return None, None, {"ci_source": "marginalized lambda (skipped: invalid noise)"}

    lams = ev.lambda_grid(float(lam_opt) / sigma_sq)
    try:
        problem = ev.EvidenceProblem.build(A, b, penalty, sigma_sq)
    except ValueError as exc:
        return None, None, {"ci_source": f"marginalized lambda (skipped: {exc})"}

    posterior = ev.lambda_posterior(lams, problem.curve(lams))

    means, stds = [], []
    for lam_k in lams:
        mu_k, cov_k = problem.posterior(float(lam_k))
        means.append(_gamma_of(mu_k[n_base:], phi))
        std_theta = np.sqrt(np.maximum(np.diag(cov_k)[n_base:], 0.0))
        stds.append(std_theta if phi is None
                    else _propagate_std(phi, std_theta, cov_k[n_base:, n_base:]))
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)

    # 锚定在**实际解**上：无约束高斯后验的峰值低于带非负约束的 QP 解（实测峰值 228 vs 393），
    # 直接把无约束后验当分布会得到包不住解的区间。这里按"约束解的 Laplace 近似"处理：
    # 以用户看到的 γ 为中心，形状（宽度与不对称）来自无约束后验；各 λ 之间的系统位移保留。
    map_index = int(np.argmin(np.abs(np.log10(lams) - np.log10(posterior["map"]))))
    offsets = means - means[map_index]
    base = np.asarray(gamma, dtype=float)
    lower, upper = ev.mixture_quantiles(base[None, :] + offsets, stds, posterior["weights"])
    lower = np.maximum(np.asarray(lower, dtype=float), 0.0)
    upper = np.asarray(upper, dtype=float)

    # 区间按定义必须包含解本身；极端情况下钳制一次并如实标记（不偷偷改数）
    clamped = int(np.sum((lower > base) | (upper < base)))
    lower = np.minimum(lower, base)
    upper = np.maximum(upper, base)

    cond_lower, cond_upper = _bounds_from_std(base, stds[map_index])
    info = {
        "ci_source": "marginalized lambda (evidence-weighted, Laplace at the constrained solution)",
        "noise_sigma_sq": sigma_sq,
        "noise_sigma_sq_raw": sigma_sq_raw,
        "evidence_effective_dof": effective_dof,
        "evidence_lambda_map": float(posterior["map"]) * sigma_sq,
        "lambda_ci_95": (float(posterior["ci_low"]) * sigma_sq,
                         float(posterior["ci_high"]) * sigma_sq),
        "lambda_spread_decades": float(posterior["spread_decades"]),
        "lambda_at_grid_edge": bool(posterior["at_edge"]),
        "evidence_grid_points": int(lams.size),
        # 有多少个点因为"λ 引起的系统位移大于后验宽度"被钳到解本身（应为 0；非 0 说明近似吃紧）
        "intervals_clamped_to_solution": clamped,
        "evidence_conditional_width_median": _median_band(cond_lower, cond_upper, gamma),
        "evidence_marginal_width_median": _median_band(lower, upper, gamma),
    }
    return lower, upper, info


def _bounds_from_std(gamma, std):
    return np.clip(gamma - 1.96 * std, 0, None), gamma + 1.96 * std


def _propagate_std(phi, std_theta, cov_theta=None):
    """把系数空间的不确定度传播到 γ = Φθ。

    有协方差矩阵时用 Φ·Σ·Φᵀ 的对角线；否则用 Φ²·var 的对角近似。
    """
    if phi is None:
        return std_theta
    if cov_theta is None:
        return np.sqrt(np.maximum((phi ** 2) @ (std_theta ** 2), 0.0))
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", phi, cov_theta, phi), 0.0))


def _confidence_bounds(config, A, b, mu, n_base, N_tau, gamma, penalty, lam_opt, reg, scale_z,
                       l1_shift=None, phi=None):
    """95% 置信上下界与对应的诊断信息。

    返回 `(lower, upper, info)`；`info` 会被并入 `DRTResult.diagnostics`，
    便于用户判断这条曲线的不确定度是怎么来的（方法、有效自由度、噪声方差）。
    基函数框架下，系数空间的不确定度会经 Φ 传播到 γ。
    """
    if config.ci_method == "None":
        return None, None, {}

    residual = b - A @ mu
    sigma_sq_raw = float(np.sum(residual ** 2) / max(len(b) - len(mu), 1))
    # 三条以 σ² 为尺度的路径统一使用有效自由度校正（朴素估计在欠定系统上会差一个数量级）
    sigma_sq, effective_dof = corrected_noise_variance(A, b, penalty, n_base, lam_opt, residual)

    if config.ci_method == "Marginalized Lambda (Evidence)":
        return _marginalized_lambda_bounds(A, b, penalty, n_base, gamma, phi, lam_opt, mu,
                                          sigma_sq, sigma_sq_raw, effective_dof)

    H_full = A.T @ A + lam_opt * penalty
    if n_base > 0:
        H_full[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)

    if config.ci_method == "Bayesian Posterior" and reg is not None and hasattr(reg, "sigma_"):
        n_features = A.shape[1]
        std_w = np.zeros(n_features)
        cov_w = np.zeros((n_features, n_features))
        if reg.sigma_.shape[0] == n_features:
            std_w = np.sqrt(np.maximum(np.diag(reg.sigma_), 0)) * scale_z
            cov_w = reg.sigma_ * (scale_z ** 2)
        else:
            active = getattr(reg, "lambda_", np.ones(n_features)) < 10000.0
            if int(np.sum(active)) != reg.sigma_.shape[0]:
                active = np.abs(reg.coef_) > 1e-10
            if int(np.sum(active)) == reg.sigma_.shape[0]:
                std_w[active] = np.sqrt(np.maximum(np.diag(reg.sigma_), 0)) * scale_z
                cov_w[np.ix_(active, active)] = reg.sigma_ * (scale_z ** 2)
        std_theta = std_w[n_base:]
        if phi is None:
            lower, upper = _bounds_from_std(gamma, std_theta)
        else:
            lower, upper = _bounds_from_std(gamma, _propagate_std(phi, std_theta, cov_w[n_base:, n_base:]))
        return lower, upper, {"ci_source": "ARD posterior"}

    if config.ci_method == "Bayesian Posterior":
        # 非 ARD（Analytical MAP）路径没有 reg 后验：用线性高斯 MAP 后验协方差给区间，
        # 而不是落空 —— 早先这里直接掉到函数末尾返回 (None, None, {})，
        # 用户选了 "Bayesian Posterior" 却什么区间都没有，诊断里也没有 ci_source。
        cov = _posterior_covariance(H_full, sigma_sq)
        std_theta = np.sqrt(np.maximum(np.diag(cov)[n_base:], 0.0))
        lower, upper = _bounds_from_std(
            gamma, _propagate_std(phi, std_theta, cov[n_base:, n_base:]))
        return lower, upper, {
            "ci_source": "MAP posterior covariance (Analytical; ARD posterior unavailable)",
            "noise_sigma_sq": float(sigma_sq),
            "noise_effective_dof": float(effective_dof),
        }

    if config.ci_method in ("Bayesian Covariance", "Bayesian Posterior Sampling"):
        # 线性高斯模型 + 高斯先验 N(0, (lambda*L)^-1) 下的后验协方差 Sigma = sigma^2 * H^-1。
        # 诚实边界：这是**无约束**后验（未考虑非负截断），属于标准工程近似；
        # 但它有明确的统计含义，且比"激活集子块求逆"对阈值不敏感。
        cov = _posterior_covariance(H_full, sigma_sq)
        std_theta = np.sqrt(np.maximum(np.diag(cov)[n_base:], 0.0))
        std_gamma = _propagate_std(phi, std_theta, cov[n_base:, n_base:])

        # 有效自由度 gamma_eff = n_params - lambda * tr(H^-1 L)：数据究竟约束了多少参数
        try:
            trace_term = float(np.trace(np.linalg.solve(H_full, penalty)))
        except np.linalg.LinAlgError:
            trace_term = float(np.trace(np.linalg.pinv(H_full) @ penalty))
        n_parameters = int(A.shape[1])
        info = {
            "effective_dof": float(n_parameters - lam_opt * trace_term),
            "noise_sigma_sq": float(sigma_sq),
            "noise_sigma_sq_raw": float(sigma_sq_raw),
            "noise_effective_dof": float(effective_dof),
        }

        if config.ci_method == "Bayesian Posterior Sampling":
            # 从后验直接抽样再取分位数：不需要假设对称性，且非负截断后天然给出**非对称**区间。
            lower, upper = _posterior_percentiles(mu, cov, n_base, phi, gamma)
            info["ci_source"] = "posterior sampling (Gaussian, clipped at 0)"
            info["posterior_draws"] = _POSTERIOR_DRAWS
            return lower, upper, info

        lower, upper = _bounds_from_std(gamma, std_gamma)
        info["ci_source"] = "Bayesian posterior covariance"
        return lower, upper, info

    if config.ci_method == "KKT Active Set":
        # 激活集必须在**系数**空间判定（非负约束加在 θ 上）；用 γ 的量级去筛 θ 是错的：
        # 基函数框架下 θ 与 γ 尺度不同，会筛出空集，置信带宽度直接变成 0。
        max_coef = float(np.max(mu[n_base:])) if N_tau and np.size(mu[n_base:]) else 1.0
        base_active = mu[:n_base] > 1e-4 if n_base > 0 else np.array([], dtype=bool)
        drt_active = mu[n_base:] > (max_coef * 0.01)
        active_idx = np.concatenate([base_active, drt_active]) if n_base > 0 else drt_active
        if not np.any(active_idx):
            return None, None, {}
        H_active = H_full[np.ix_(active_idx, active_idx)]
        try:
            cov_active = sigma_sq * np.linalg.inv(H_active + 1e-5 * np.eye(H_active.shape[0]))
        except np.linalg.LinAlgError:
            return None, None, {}

        std_coef = np.zeros_like(mu)
        std_coef[active_idx] = np.sqrt(np.maximum(np.diag(cov_active), 0))
        std_theta = std_coef[n_base:]
        if phi is None:
            lower, upper = _bounds_from_std(gamma, std_theta)
            return lower, upper, {"ci_source": "KKT active set"}

        n_active_base = int(np.sum(base_active)) if n_base > 0 else 0
        drt_positions = np.nonzero(np.asarray(active_idx)[n_base:])[0]
        cov_theta = np.zeros((N_tau, N_tau))
        cov_theta[np.ix_(drt_positions, drt_positions)] = cov_active[n_active_base:, n_active_base:]
        lower, upper = _bounds_from_std(gamma, _propagate_std(phi, std_theta, cov_theta))
        return lower, upper, {"ci_source": "KKT active set"}

    if config.ci_method == "Bootstrap Wild":
        # wild bootstrap：残差乘 Rademacher 权重 (±1)，而不是有放回重抽。
        # 电化学数据的噪声通常随 |Z| 变化（异方差），符号扰动比重抽更贴合这种结构。
        rng = np.random.default_rng(_CI_SEED)
        samples = []
        failures = 0
        for _ in range(_CI_BOOTSTRAP_ROUNDS):
            signs = rng.choice(np.array([-1.0, 1.0]), size=len(b))
            b_boot = A @ mu + signs * residual
            try:
                mu_boot = eng.solve_nonneg_qp(A, b_boot, penalty, lam_opt, n_base, l1_shift)
                samples.append(_gamma_of(mu_boot[n_base:], phi))
            except Exception:
                failures += 1
        if len(samples) < 2:
            return None, None, {
                "ci_source": "wild bootstrap (failed)",
                "bootstrap_failures": failures,
            }
        lower, upper = _bounds_from_std(gamma, np.std(np.array(samples), axis=0))
        info = {"bootstrap_rounds": _CI_BOOTSTRAP_ROUNDS,
                "bootstrap_successes": len(samples),
                "ci_source": "wild bootstrap (Rademacher weights)"}
        if failures:
            info["bootstrap_failures"] = failures
        return lower, upper, info

    if config.ci_method == "Bootstrap Residuals":
        # 与 Wild 一样必须用固定种子：可信区间属于报告级结果，必须可复现
        rng = np.random.default_rng(_CI_SEED)
        samples = []
        failures = 0
        for _ in range(_CI_BOOTSTRAP_ROUNDS):
            b_boot = A @ mu + rng.choice(residual, size=len(b), replace=True)
            try:
                mu_boot = eng.solve_nonneg_qp(A, b_boot, penalty, lam_opt, n_base, l1_shift)
                samples.append(_gamma_of(mu_boot[n_base:], phi))
            except Exception:
                failures += 1
        if len(samples) < 2:
            return None, None, {
                "ci_source": "residual bootstrap (failed)",
                "bootstrap_failures": failures,
            }
        lower, upper = _bounds_from_std(gamma, np.std(np.array(samples), axis=0))
        info = {"bootstrap_rounds": _CI_BOOTSTRAP_ROUNDS,
                "bootstrap_successes": len(samples),
                "ci_source": "residual bootstrap (resampled residuals)"}
        if failures:
            info["bootstrap_failures"] = failures
        return lower, upper, info

    return None, None, {}


def _track_peaks(config: DRTConfig, tau_vec, gamma, d_ln_tau) -> dict:
    """按给定峰位初值做峰分解，输出各峰面积/时间常数及其 95% 误差。

    统一走 `core.peaks` 的唯一分峰实现，遵循 `config.peak_model` 与
    `config.peak_n_selection`。早先这里固定调用伪 Voigt，完全忽略 `peak_model`：
    用户选了 ZARC / Cole-Davidson，报告里的峰面积仍来自伪 Voigt。
    """
    results = {}
    init_taus = list(config.peak_tau_positions or ())
    if not (config.peak_deconv_enabled and init_taus):
        return results

    from core.peaks import fit_peaks, select_peak_count

    ln_tau = np.log(tau_vec)
    model = getattr(config, "peak_model", None) or "Pseudo-Voigt"
    try:
        if getattr(config, "peak_n_selection", "Manual") == "Auto (BIC)":
            upper_count = max(len(init_taus), 5)
            fit, _table = select_peak_count(
                ln_tau, gamma, model=model,
                counts=tuple(range(1, upper_count + 1)),
                criterion="BIC", init_taus=init_taus)
        else:
            fit = fit_peaks(ln_tau, gamma, model=model, init_taus=init_taus)
    except Exception as exc:
        # 拟合失败不再伪装成"面积为 0、误差为 0"：标 nan + 写明原因
        results["peaks_status"] = f"峰分解失败（{type(exc).__name__}: {exc}）"
        for index, tau_val in enumerate(init_taus, start=1):
            results[f"R_Peak_{index}"] = float("nan")
            results[f"R_Peak_{index}_Err"] = float("nan")
            results[f"Tau_Peak_{index}"] = float(tau_val)
            results[f"Tau_Peak_{index}_Err"] = float("nan")
        return results

    if not fit.success and fit.message:
        results["peaks_status"] = fit.message

    for index, component in enumerate(fit.components, start=1):
        params = component.params
        errors = component.errors or {}
        area = float(component.area)
        if fit.model == "Pseudo-Voigt":
            amp = max(float(params.get("amp", 0.0)), 1e-12)
            sigma = max(float(params.get("sigma", 1e-4)), 1e-4)
            rel_err = float(np.sqrt(
                (float(errors.get("amp", 0.0)) / amp) ** 2
                + (float(errors.get("sigma", 0.0)) / sigma) ** 2))
            tau_val = float(np.exp(params.get("ln_tau", 0.0)))
            tau_err = float(tau_val * float(errors.get("ln_tau", 0.0)) * 1.96)
        else:
            resistance = max(float(params.get("R", 0.0)), 1e-12)
            rel_err = float(errors.get("R", 0.0)) / resistance
            tau_val = float(np.exp(params.get("ln_tau0", 0.0)))
            tau_err = float(tau_val * float(errors.get("ln_tau0", 0.0)) * 1.96)
        results[f"R_Peak_{index}"] = area
        results[f"R_Peak_{index}_Err"] = float(area * rel_err * 1.96)
        results[f"Tau_Peak_{index}"] = tau_val
        results[f"Tau_Peak_{index}_Err"] = tau_err
    return results


def _r_squared(z_exp, residual) -> float:
    total = float(np.sum(np.abs(z_exp - np.mean(z_exp)) ** 2))
    if total <= 0:
        return 1.0
    return float(1.0 - np.sum(np.abs(residual) ** 2) / total)
