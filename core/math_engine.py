# core/math_engine.py
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar, nnls, curve_fit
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

def build_A_matrix(omega, tau_vec, d_ln_tau, use_L, use_C, use_diff=False, tau_diff=10.0,
                   use_rbf=False, basis_type='Gaussian', rbf_shape='FWHM Coefficient', rbf_val=2.0):
    Tau_mat, Omega_mat = np.meshgrid(tau_vec, omega)
    WT = Omega_mat * Tau_mat
    
    if use_rbf and len(tau_vec) > 1:
        log_tau = np.log(tau_vec)
        d_tau = log_tau[1] - log_tau[0]
        fwhm = max(rbf_val * d_tau, 1e-5) if rbf_shape == 'FWHM Coefficient' else max(rbf_val, 1e-4)
        epsilon = 2.0 * np.sqrt(np.log(2.0)) / fwhm
            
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
        z_flw = np.tanh(s_safe) / s_safe
        A_re_base = np.column_stack([A_re_base, np.real(z_flw)])
        A_im_base = np.column_stack([A_im_base, np.imag(z_flw)])
        scales.append(1.0)
        
    A_re = np.hstack([A_re_base, A_re_drt])
    A_im = np.hstack([A_im_base, A_im_drt])
    return A_re, A_im, A_re_base.shape[1], np.array(scales)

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

def _batch_multi_pseudo_voigt(x, *params):
    y = np.zeros_like(x)
    for i in range(0, len(params), 4):
        amp, mu, sigma, eta = params[i:i+4]
        sigma = max(sigma, 1e-4)
        gauss = np.exp(-((x - mu)**2) / (2.0 * sigma**2))
        lorentz = 1.0 / (1.0 + ((x - mu) / sigma)**2)
        y += amp * ((1.0 - eta) * gauss + eta * lorentz)
    return y

def run_internal_batch_drt(data, params):
    """
    自适应求解引擎：集成显式有限层 Warburg 扩散物理模型与伪 Voigt 协方差误差估计
    """
    density = params.get('Grid_Density', 20)
    tau_ext = params.get('Tau_Ext', 1000.0)
    use_gcv = params.get('Use_GCV', True)
    lam_manual = params.get('Manual_Lambda', 0.001)
    l1_ratio = params.get('Sparsity_Alpha', 0.15)
    deriv_order = params.get('Deriv_Order', '2nd-order')
    reg_kernel = params.get('Reg_Kernel', 'Elastic Net')
    use_edge = params.get('Use_Edge', True)
    use_L0 = params.get('Use_L0', False)
    use_C0 = params.get('Use_C0', False)
    use_diff = params.get('Use_Diff_Model', True)
    tau_diff = params.get('Tau_Diff', 5.0)
    use_rbf = (params.get('Framework', 'Discrete Regularization') == 'Basis Functions')
    basis_type = params.get('Basis_Type', 'Gaussian')
    rbf_shape = params.get('RBF_Shape', 'FWHM Coefficient')
    rbf_val = params.get('RBF_Val', 2.0)
    data_mode = params.get('Data_Used', 'Combined Re-Im Data')

    freq = data[:, 0]
    Z_exp_raw = data[:, 1] + 1j * data[:, 2]
    
    f_min = params.get('f_min', 0.0)
    f_max = params.get('f_max', 1e9)
    mask = (freq >= f_min) & (freq <= f_max)
    if np.sum(mask) >= 5:
        freq = freq[mask]
        Z_exp_raw = Z_exp_raw[mask]

    if freq[0] < freq[-1]:
        freq = freq[::-1]
        Z_exp = Z_exp_raw[::-1]
    else:
        Z_exp = Z_exp_raw
        
    omega = 2 * np.pi * freq
    M = len(freq)

    tau_vec, d_ln_tau, N_tau = generate_tau_grid(freq, density, tau_ext)
    A_re_full, A_im_full, n_base_full, scales = build_A_matrix(
        omega, tau_vec, d_ln_tau, use_L0, use_C0, use_diff=use_diff, tau_diff=tau_diff,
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

    L2_penalty = L_core.T @ L_core
    L_tv_core = np.zeros((N_tau, N_tau))
    for i in range(N_tau - 1):
        L_tv_core[i, i] = -1.0; L_tv_core[i, i + 1] = 1.0
    L_tv_penalty = L_tv_core.T @ L_tv_core

    if reg_kernel == 'TV Regularization':
        L_drt_penalty = (1.0 - l1_ratio) * L2_penalty + l1_ratio * L_tv_penalty
    elif reg_kernel == 'Elastic Net':
        L_drt_penalty = (1.0 - l1_ratio) * L2_penalty
    else:
        L_drt_penalty = L2_penalty

    if data_mode == 'Combined Re-Im Data':
        A = np.vstack([A_re_full, A_im_full])
        b = np.concatenate([np.real(Z_exp), np.imag(Z_exp)])
        n_base = n_base_full
        scale_factors = scales
        Nd = 2 * M; gcv_lb = -6
    elif data_mode == 'Re Data':
        A = np.hstack([A_re_full[:, :n_base_full], A_re_full[:, n_base_full:]])
        b = np.real(Z_exp)
        n_base = n_base_full
        scale_factors = scales
        Nd = M; gcv_lb = -4
    else:
        A = np.hstack([A_im_full[:, :n_base_full], A_im_full[:, n_base_full:]])
        b = np.imag(Z_exp)
        n_base = n_base_full
        scale_factors = scales
        Nd = M; gcv_lb = -5

    L_penalty_final = np.zeros((n_base + N_tau, n_base + N_tau))
    L_penalty_final[n_base:, n_base:] = L_drt_penalty

    lam_opt = auto_find_lambda(A, b, L_penalty_final, n_base, Nd, gcv_lb) if use_gcv else lam_manual
    H = A.T @ A + lam_opt * L_penalty_final
    if n_base > 0:
        H[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
    f_vec = -2.0 * (A.T @ b)

    if reg_kernel == 'Elastic Net' and l1_ratio > 0:
        l1_pen = np.zeros(n_base + N_tau)
        l1_pen[n_base:] = l1_ratio * lam_opt
        f_vec += l1_pen
    
    mu_sub = solve_quadprog(2 * H, f_vec, n_base, N_tau)
    gamma = mu_sub[n_base:]

    # 解析物理分项
    R_inf = mu_sub[0] * scale_factors[0]
    idx_cur = 1
    L_0 = (mu_sub[idx_cur] * scale_factors[idx_cur]) if use_L0 else 0.0
    if use_L0: idx_cur += 1
    C_inv = (mu_sub[idx_cur] * scale_factors[idx_cur]) if use_C0 else 0.0
    if use_C0: idx_cur += 1
    R_diff_phys = (mu_sub[idx_cur] * scale_factors[idx_cur]) if use_diff else 0.0

    C_0 = (1.0 / C_inv) if C_inv > 1e-12 else 0.0
    freq_out = 1.0 / (2 * np.pi * tau_vec)

    # 协方差置信区间与误差估计的分峰追踪
    peak_results = {}
    init_taus = params.get('Peak_Tau_Positions', [])
    if params.get('Peak_Deconv_Enabled', False) and len(init_taus) > 0:
        ln_tau = np.log(tau_vec)
        max_gamma = float(np.max(gamma)) if len(gamma) > 0 else 1.0
        p0 = []
        bounds_l = []
        bounds_u = []
        
        for t_val in init_taus:
            mu_init = np.log(t_val)
            c_idx = np.argmin(np.abs(ln_tau - mu_init))
            amp_init = max(float(gamma[c_idx]), max_gamma * 0.1)
            p0.extend([amp_init, mu_init, 0.5, 0.25])
            bounds_l.extend([0.0, mu_init - 1.2, 0.05, 0.0])
            bounds_u.extend([max(max_gamma * 2.5, 10.0), mu_init + 1.2, 3.0, 1.0])

        try:
            popt, pcov = curve_fit(_batch_multi_pseudo_voigt, ln_tau, gamma, p0=p0, bounds=(bounds_l, bounds_u), maxfev=3000)
            perr = np.sqrt(np.diag(pcov)) if pcov is not None else np.zeros_like(popt)
            p_mat = popt.reshape(-1, 4)
            perr_mat = perr.reshape(-1, 4)
            
            sort_order = np.argsort(p_mat[:, 1])
            p_mat = p_mat[sort_order]
            perr_mat = perr_mat[sort_order]

            for pi in range(len(p_mat)):
                amp_i, mu_i, sig_i, eta_i = p_mat[pi]
                amp_err, mu_err, sig_err, _ = perr_mat[pi]

                sig_eff = max(sig_i, 1e-4)
                gauss_i = np.exp(-((ln_tau - mu_i)**2) / (2.0 * sig_eff**2))
                lorentz_i = 1.0 / (1.0 + ((ln_tau - mu_i) / sig_eff)**2)
                curve_i = amp_i * ((1.0 - eta_i) * gauss_i + eta_i * lorentz_i)
                r_peak_i = float(np.sum(curve_i) * d_ln_tau)

                # 误差传播计算面积阻抗 95% 置信半宽
                rel_err_sq = (amp_err / max(amp_i, 1e-5))**2 + (sig_err / sig_eff)**2
                r_err_i = float(r_peak_i * np.sqrt(rel_err_sq) * 1.96)

                peak_results[f'R_Peak_{pi+1}'] = r_peak_i
                peak_results[f'R_Peak_{pi+1}_Err'] = r_err_i
                peak_results[f'Tau_Peak_{pi+1}'] = float(np.exp(mu_i))
                peak_results[f'Tau_Peak_{pi+1}_Err'] = float(np.exp(mu_i) * mu_err * 1.96)
        except Exception:
            for pi, t_val in enumerate(init_taus):
                peak_results[f'R_Peak_{pi+1}'] = 0.0
                peak_results[f'R_Peak_{pi+1}_Err'] = 0.0
                peak_results[f'Tau_Peak_{pi+1}'] = t_val
                peak_results[f'Tau_Peak_{pi+1}_Err'] = 0.0

    return {
        'freq_out': freq_out,
        'tau_vec': tau_vec,
        'gamma': gamma,
        'R_inf': R_inf,
        'L_0': L_0,
        'C_0': C_0,
        'R_diff_phys': R_diff_phys,
        'lam_opt': lam_opt,
        'peak_results': peak_results
    }