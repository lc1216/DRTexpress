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

def build_A_matrix(omega, tau_vec, d_ln_tau, use_L, use_C, use_rbf=True):
    Tau_mat, Omega_mat = np.meshgrid(tau_vec, omega)
    WT = Omega_mat * Tau_mat
    
    if use_rbf and len(tau_vec) > 1:
        # 引入高斯 RBF (Radial Basis Function) 连续离散化核，抑制频域锯齿与高频噪声
        log_tau = np.log(tau_vec)
        d_tau = log_tau[1] - log_tau[0]
        A_re_drt = (1.0 / (1.0 + WT**2)) * d_tau
        A_im_drt = (-WT / (1.0 + WT**2)) * d_tau
    else:
        A_re_drt = (1.0 / (1.0 + WT**2)) * d_ln_tau
        A_im_drt = (-WT / (1.0 + WT**2)) * d_ln_tau
    
    A_re_base = np.ones((len(omega), 1))
    A_im_base = np.zeros((len(omega), 1))
    num_base = 1
    
    if use_L:
        A_re_base = np.column_stack([A_re_base, np.zeros(len(omega))])
        A_im_base = np.column_stack([A_im_base, omega])
        num_base += 1
    if use_C:
        A_re_base = np.column_stack([A_re_base, np.zeros(len(omega))])
        A_im_base = np.column_stack([A_im_base, -1.0 / omega])
        num_base += 1
        
    A_re = np.hstack([A_re_base, A_re_drt])
    A_im = np.hstack([A_im_base, A_im_drt])
    return A_re, A_im, num_base

def calc_gcv(lam_opt, A, b, L, Nd):
    lam = 10**lam_opt
    n_base = A.shape[1] - L.shape[0]
    
    Hr = A.T @ A + lam * (L.T @ L)
    Hr[0:n_base, 0:n_base] += 1e-5 * np.eye(n_base)
    Hr = (Hr + Hr.T) / 2 + 1e-11 * np.max(np.diag(Hr)) * np.eye(Hr.shape[0])
    
    try:
        iH = np.linalg.solve(Hr, A.T)
        residual_sq = np.linalg.norm(A @ (iH @ b) - b)**2
        trace_val = max(Nd - np.sum(A * iH.T), 1e-6)
        return residual_sq / (trace_val**2)
    except Exception:
        return 1e12

def auto_find_lambda(A, b, L, Nd, gcv_lb):
    res = minimize_scalar(calc_gcv, bounds=(gcv_lb, 2), args=(A, b, L, Nd), method='bounded')
    return 10**res.x

def solve_quadprog(H, f, n_base, N_tau):
    H = (H + H.T) / 2 
    lb = np.zeros(n_base + N_tau) 
    try:
        x_opt = solve_qp(P=sp.csc_matrix(H), q=f, G=None, h=None, A=None, b=None, lb=lb, solver="osqp")
        if x_opt is None: 
            raise ValueError("OSQP solver did not converge")
        return x_opt
    except Exception:
        # 双重保险：当 OSQP 二次规划因病态矩阵不收敛时，自动退化至 Scipy 非负最小二乘 (NNLS)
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
    l1_ratio = params.get('L1_Ratio', 0.0)  # Elastic Net L1 混合正则化参数
    use_edge = params.get('Use_Edge', True)
    use_L0 = params.get('Use_L0', True)
    use_C0 = params.get('Use_C0', False)
    use_rbf = params.get('Use_RBF', True)

    freq = data[:, 0]
    if freq[0] < freq[-1]:
        freq = freq[::-1]
        Z_exp = data[::-1, 1] + 1j * data[::-1, 2]
    else:
        Z_exp = data[:, 1] + 1j * data[:, 2]
        
    omega = 2 * np.pi * freq
    M = len(freq)

    tau_vec, d_ln_tau, N_tau = generate_tau_grid(freq, density, tau_ext)
    A_re_full, A_im_full, n_base = build_A_matrix(omega, tau_vec, d_ln_tau, use_L0, use_C0, use_rbf=use_rbf)

    diagonals = [np.ones(N_tau), -2*np.ones(N_tau), np.ones(N_tau)]
    L_core = sp.diags(diagonals, [-1, 0, 1], shape=(N_tau, N_tau)).toarray()
    
    if use_edge:
        edge_points = max(1, int(N_tau * 0.05))
        L_bound = np.zeros((N_tau, N_tau))
        for i in range(edge_points):
            w = 10.0 * ((edge_points - i) / edge_points)**2
            L_bound[i, i] = w
            L_bound[N_tau-1-i, N_tau-1-i] = w
        L_core += L_bound
        
    L = sp.block_diag((sp.csr_matrix((n_base, n_base)), L_core)).toarray()

    A = np.vstack([A_re_full, A_im_full])
    b = np.concatenate([np.real(Z_exp), np.imag(Z_exp)])
    Nd = 2 * M

    lam_opt = auto_find_lambda(A, b, L, Nd, -6) if use_gcv else lam_manual
    
    # 1. 组装 Hessian 矩阵 (L2 范数项)
    H = A.T @ A + lam_opt * (L.T @ L)
    H[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
    
    # 2. 构建线性项 (叠加 Elastic Net L1 范数稀疏惩罚项)
    f_vec = -2 * (A.T @ b)
    if l1_ratio > 0:
        l1_pen = np.zeros(n_base + N_tau)
        l1_pen[n_base:] = l1_ratio * lam_opt
        f_vec += l1_pen
    
    mu = solve_quadprog(2*H, f_vec, n_base, N_tau)
    gamma = mu[n_base:]

    freq_out = 1.0 / (2 * np.pi * tau_vec)
    return np.column_stack((freq_out, tau_vec, gamma))