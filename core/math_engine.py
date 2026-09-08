# core/math_engine.py
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar, nnls
from qpsolvers import solve_qp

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

def build_A_matrix(omega, tau_vec, d_ln_tau, use_L, use_C, 
                   use_rbf=False, basis_type='Gaussian', rbf_shape='FWHM Coefficient', rbf_val=2.0):
    """
    构建电化学阻抗映射矩阵。
    核心升级：对物理电感 L0 与电容 C0 列引入无量纲自适应缩放标尺 (scale_factors)，
    将待估参数动态平移至 ~1.0 数量级，防止 Hessian 矩阵条件数雪崩。
    """
    Tau_mat, Omega_mat = np.meshgrid(tau_vec, omega)
    WT = Omega_mat * Tau_mat
    
    if use_rbf and len(tau_vec) > 1:
        log_tau = np.log(tau_vec)
        d_tau = log_tau[1] - log_tau[0]
        
        if rbf_shape == 'FWHM Coefficient':
            fwhm = max(rbf_val * d_tau, 1e-5)
            epsilon = 2.0 * np.sqrt(np.log(2.0)) / fwhm
        else:
            epsilon = max(rbf_val, 1e-4)
            
        log_tau_diff = log_tau[:, None] - log_tau[None, :]
        Phi = get_rbf_kernel(log_tau_diff, basis_type=basis_type, epsilon=epsilon)
        
        A_re_raw = (1.0 / (1.0 + WT**2)) * d_tau
        A_im_raw = (-WT / (1.0 + WT**2)) * d_tau
        
        A_re_drt = A_re_raw @ Phi
        A_im_drt = A_im_raw @ Phi
    else:
        A_re_drt = (1.0 / (1.0 + WT**2)) * d_ln_tau
        A_im_drt = (-WT / (1.0 + WT**2)) * d_ln_tau
    
    A_re_base = np.ones((len(omega), 1))
    A_im_base = np.zeros((len(omega), 1))
    num_base = 1
    scales = [1.0]  # R_inf 标尺为 1
    
    if use_L:
        # 针对高频极限自动计算电感列预条件标尺 (通常为 1e-6 数量级)
        scale_L = 1.0 / np.max(omega) if np.max(omega) > 0 else 1e-6
        scales.append(scale_L)
        A_re_base = np.column_stack([A_re_base, np.zeros(len(omega))])
        A_im_base = np.column_stack([A_im_base, omega * scale_L])
        num_base += 1
        
    if use_C:
        # 针对低频极限自动计算电容列预条件标尺
        scale_C = np.min(omega) if np.min(omega) > 0 else 1.0
        scales.append(scale_C)
        A_re_base = np.column_stack([A_re_base, np.zeros(len(omega))])
        A_im_base = np.column_stack([A_im_base, (-1.0 / omega) * scale_C])
        num_base += 1
        
    A_re = np.hstack([A_re_base, A_re_drt])
    A_im = np.hstack([A_im_base, A_im_drt])
    return A_re, A_im, num_base, np.array(scales)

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

def solve_quadprog(H, f, n_base, N_tau):
    H = (H + H.T) / 2.0
    lb = np.zeros(n_base + N_tau) 
    try:
        x_opt = solve_qp(P=sp.csc_matrix(H), q=f, G=None, h=None, A=None, b=None, lb=lb, solver="osqp")
        if x_opt is None: 
            raise ValueError("OSQP solver divergence")
        return x_opt
    except Exception:
        try:
            vals, vecs = np.linalg.eigh(H)
            vals = np.maximum(vals, 1e-12)
            A_eff = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
            b_eff = -np.linalg.solve(A_eff.T, f / 2.0)
            x_opt, _ = nnls(A_eff, b_eff)
            return x_opt
        except Exception as e:
            raise ValueError(f"二次规划与退化求解均失败: {str(e)}")

def run_internal_batch_drt(data, params):
    density = params.get('Grid_Density', 20)
    tau_ext = params.get('Tau_Ext', 1000.0)
    use_gcv = params.get('Use_GCV', True)
    lam_manual = params.get('Manual_Lambda', 0.001)
    l1_ratio = params.get('L1_Ratio', 0.15)
    deriv_order = params.get('Deriv_Order', '2nd-order')
    reg_kernel = params.get('Reg_Kernel', 'Elastic Net')
    use_edge = params.get('Use_Edge', True)
    use_L0 = params.get('Use_L0', False)
    use_C0 = params.get('Use_C0', False)
    use_rbf = params.get('Use_RBF', False)
    basis_type = params.get('Basis_Type', 'Gaussian')
    rbf_shape = params.get('RBF_Shape', 'FWHM Coefficient')
    rbf_val = params.get('RBF_Val', 2.0)

    freq = data[:, 0]
    if freq[0] < freq[-1]:
        freq = freq[::-1]
        Z_exp = data[::-1, 1] + 1j * data[::-1, 2]
    else:
        Z_exp = data[:, 1] + 1j * data[:, 2]
        
    omega = 2 * np.pi * freq
    M = len(freq)

    tau_vec, d_ln_tau, N_tau = generate_tau_grid(freq, density, tau_ext)
    A_re_full, A_im_full, n_base, scales = build_A_matrix(
        omega, tau_vec, d_ln_tau, use_L0, use_C0, 
        use_rbf=use_rbf, basis_type=basis_type, rbf_shape=rbf_shape, rbf_val=rbf_val
    )

    L_core = np.zeros((N_tau, N_tau))
    if deriv_order == '1st-order':
        for i in range(N_tau - 1):
            L_core[i, i] = -1.0; L_core[i, i + 1] = 1.0
    else:
        for i in range(1, N_tau - 1):
            L_core[i, i - 1] = 1.0; L_core[i, i] = -2.0; L_core[i, i + 1] = 1.0
        L_core[0, 0] = -1.0; L_core[0, 1] = 1.0
        L_core[-1, -1] = 1.0; L_core[-1, -2] = -1.0
    
    if use_edge:
        edge_points = max(1, int(N_tau * 0.05))
        for i in range(edge_points):
            w = 10.0 * ((edge_points - i) / edge_points)**2
            L_core[i, i] += w
            L_core[N_tau - 1 - i, N_tau - 1 - i] += w
        
    L_main = np.zeros((n_base + N_tau, n_base + N_tau))
    L_main[n_base:, n_base:] = L_core
    L2_penalty = L_main.T @ L_main

    L_tv_core = np.zeros((N_tau, N_tau))
    for i in range(N_tau - 1):
        L_tv_core[i, i] = -1.0; L_tv_core[i, i + 1] = 1.0
    L_tv_full = np.zeros((n_base + N_tau, n_base + N_tau))
    L_tv_full[n_base:, n_base:] = L_tv_core
    L_tv_penalty = L_tv_full.T @ L_tv_full

    if reg_kernel == 'TV Regularization':
        L_penalty_final = (1.0 - l1_ratio) * L2_penalty + l1_ratio * L_tv_penalty
    elif reg_kernel == 'Elastic Net':
        L_penalty_final = (1.0 - l1_ratio) * L2_penalty
    else:
        L_penalty_final = L2_penalty

    A = np.vstack([A_re_full, A_im_full])
    b = np.concatenate([np.real(Z_exp), np.imag(Z_exp)])
    Nd = 2 * M

    lam_opt = auto_find_lambda(A, b, L_penalty_final, n_base, Nd, -6) if use_gcv else lam_manual
    
    H = A.T @ A + lam_opt * L_penalty_final
    if n_base > 0:
        H[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
    f_vec = -2.0 * (A.T @ b)

    if reg_kernel == 'Elastic Net' and l1_ratio > 0:
        l1_pen = np.zeros(n_base + N_tau)
        l1_pen[n_base:] = l1_ratio * lam_opt
        f_vec += l1_pen
    
    mu = solve_quadprog(2 * H, f_vec, n_base, N_tau)
    gamma = mu[n_base:]

    freq_out = 1.0 / (2 * np.pi * tau_vec)
    return np.column_stack((freq_out, tau_vec, gamma))