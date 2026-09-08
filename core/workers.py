# core/workers.py
import os
import sys
import numpy as np
import scipy.sparse as sp
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from PyQt6.QtCore import QThread, pyqtSignal
from sklearn.linear_model import ARDRegression
import core.math_engine as eng

def pseudo_voigt_func(x, amp, mu, sigma, eta=0.25):
    """
    Pseudo-Voigt 峰形模型：
    高斯核 (弥散过程) 与 洛伦兹核 (纯弛豫过程) 的线性凸组合
    eta: 洛伦兹比例因子 (0 <= eta <= 1)
    """
    sigma = max(sigma, 1e-4)
    gauss = np.exp(-((x - mu)**2) / (2.0 * sigma**2))
    lorentz = 1.0 / (1.0 + ((x - mu) / sigma)**2)
    return amp * ((1.0 - eta) * gauss + eta * lorentz)

def multi_pseudo_voigt(x, *params):
    """
    多峰解卷积混合模型：每个峰 4 个自由度 [amp, mu, sigma, eta]
    """
    y = np.zeros_like(x)
    for i in range(0, len(params), 4):
        amp, mu, sigma, eta = params[i:i+4]
        y += pseudo_voigt_func(x, amp, mu, sigma, eta)
    return y

class BaseWorker(QThread):
    finished = pyqtSignal()
    error = pyqtSignal(str)
    log_msg = pyqtSignal(str)

class GlobalInversionWorker(BaseWorker):
    result_ready = pyqtSignal(dict)

    def __init__(self, data_state, params):
        super().__init__()
        self.data = data_state
        self.p = params

    def run(self):
        try:
            f = self.data.freq
            Z_exp = self.data.Z_exp
            omega = 2 * np.pi * f
            M = len(f)
            
            tau_vec, d_ln_tau, N_tau = eng.generate_tau_grid(f, self.p.density, self.p.tau_ext)
            
            use_rbf = (getattr(self.p, 'framework', 'Discrete Regularization') == 'Basis Functions')
            basis_type = getattr(self.p, 'basis_type', 'Gaussian')
            rbf_shape = getattr(self.p, 'rbf_shape', 'FWHM Coefficient')
            rbf_val = getattr(self.p, 'rbf_val', 2.0)
            
            # 引入物理列自适应缩放 scales
            A_re_full, A_im_full, n_base_full, scales = eng.build_A_matrix(
                omega, tau_vec, d_ln_tau, self.p.use_L0, self.p.use_C0,
                use_rbf=use_rbf, basis_type=basis_type, rbf_shape=rbf_shape, rbf_val=rbf_val
            )

            deriv_order = getattr(self.p, 'deriv_order', '2nd-order')
            L_core = np.zeros((N_tau, N_tau))
            if deriv_order == '1st-order':
                for i in range(N_tau - 1):
                    L_core[i, i] = -1.0; L_core[i, i + 1] = 1.0
            else:
                for i in range(1, N_tau - 1):
                    L_core[i, i - 1] = 1.0; L_core[i, i] = -2.0; L_core[i, i + 1] = 1.0
                L_core[0, 0] = -1.0; L_core[0, 1] = 1.0
                L_core[-1, -1] = 1.0; L_core[-1, -2] = -1.0
            
            if self.p.use_edge:
                self.log_msg.emit(">> 边缘发散保护 (L_bound) 已激活。")
                edge_points = max(1, int(N_tau * 0.05))
                for i in range(edge_points):
                    w = 10.0 * ((edge_points - i) / edge_points)**2
                    L_core[i, i] += w
                    L_core[N_tau - 1 - i, N_tau - 1 - i] += w

            L2_penalty_core = L_core.T @ L_core
            L_tv_core = np.zeros((N_tau, N_tau))
            for i in range(N_tau - 1):
                L_tv_core[i, i] = -1.0; L_tv_core[i, i + 1] = 1.0
            L_tv_penalty_core = L_tv_core.T @ L_tv_core

            alpha = getattr(self.p, 'sparsity_alpha', 0.15)
            kernel = getattr(self.p, 'reg_kernel', 'Elastic Net')

            if kernel == 'TV Regularization':
                L_drt_penalty = (1.0 - alpha) * L2_penalty_core + alpha * L_tv_penalty_core
            elif kernel == 'Elastic Net':
                L_drt_penalty = (1.0 - alpha) * L2_penalty_core
            else:
                L_drt_penalty = L2_penalty_core

            data_mode = getattr(self.p, 'data_used', 'Combined Re-Im Data')
            scale_factors = [1.0]

            if data_mode == 'Combined Re-Im Data':
                self.log_msg.emit("模式: 联合实部与虚部数据 (Combined Re-Im) 全局优化...")
                A = np.vstack([A_re_full, A_im_full])
                b = np.concatenate([np.real(Z_exp), np.imag(Z_exp)])
                n_base = n_base_full
                scale_factors = scales
                Nd = 2 * M; gcv_lb = -6

            elif data_mode == 'Re Data':
                self.log_msg.emit("模式: 仅使用实部数据 (Re Data) 独立反演...")
                A_drt = A_re_full[:, n_base_full:]
                A_rinf = np.ones((M, 1))
                A = np.hstack([A_rinf, A_drt])
                b = np.real(Z_exp)
                n_base = 1
                scale_factors = [1.0]
                Nd = M; gcv_lb = -4

            else:  # Im Data
                self.log_msg.emit("模式: 仅使用虚部数据 (Im Data) 独立反演...")
                A_drt = A_im_full[:, n_base_full:]
                cols_base = []
                scale_im = []
                idx_scale = 1
                if self.p.use_L0:
                    cols_base.append(A_im_full[:, idx_scale:idx_scale+1])
                    scale_im.append(scales[idx_scale])
                    idx_scale += 1
                if self.p.use_C0:
                    cols_base.append(A_im_full[:, idx_scale:idx_scale+1])
                    scale_im.append(scales[idx_scale])
                
                if cols_base:
                    A = np.hstack([np.hstack(cols_base), A_drt])
                    n_base = len(cols_base)
                    scale_factors = scale_im
                else:
                    A = A_drt
                    n_base = 0
                    scale_factors = []
                
                b = np.imag(Z_exp)
                Nd = M; gcv_lb = -5

            L_penalty_final = np.zeros((n_base + N_tau, n_base + N_tau))
            L_penalty_final[n_base:, n_base:] = L_drt_penalty

            reg = None 
            scale_Z = 1.0
            
            if self.p.mode == 'Bayesian DRT' and self.p.bayes_method == 'ARD Regression (Sklearn)':
                self.log_msg.emit("启动机器学习 Sklearn ARD 贝叶斯内核分析...")
                lam_base = eng.auto_find_lambda(A, b, L_penalty_final, n_base, Nd, gcv_lb) if self.p.use_gcv else self.p.lam_manual
                L_chol = np.linalg.cholesky(L_penalty_final + 1e-8 * np.eye(L_penalty_final.shape[0]))
                A_aug = np.vstack([A, np.sqrt(lam_base) * L_chol.T])
                b_aug = np.concatenate([b, np.zeros(L_penalty_final.shape[0])])
                
                scale_Z = np.max(np.abs(b_aug)) if np.max(np.abs(b_aug)) > 0 else 1.0
                b_scaled = b_aug / scale_Z
                
                reg = ARDRegression(
                    fit_intercept=False, compute_score=True, 
                    max_iter=self.p.ard_max_iter, tol=self.p.ard_tol, 
                    threshold_lambda=self.p.ard_thresh
                )
                reg.fit(A_aug, b_scaled)
                mu_sub = np.clip(reg.coef_, 0, None) * scale_Z
                lam_opt = lam_base
            else:
                lam_opt = eng.auto_find_lambda(A, b, L_penalty_final, n_base, Nd, gcv_lb) if self.p.use_gcv else self.p.lam_manual
                self.log_msg.emit(f"执行鲁棒物理回归解算，使用 λ = {lam_opt:.6e}...")
                
                H = A.T @ A + lam_opt * L_penalty_final
                if n_base > 0:
                    H[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
                f_vec = -2.0 * (A.T @ b)

                if kernel == 'Elastic Net' and alpha > 0:
                    l1_penalty = np.zeros(n_base + N_tau)
                    l1_penalty[n_base:] = alpha * lam_opt
                    f_vec += l1_penalty

                mu_sub = eng.solve_quadprog(2 * H, f_vec, n_base, N_tau)

            gamma = mu_sub[n_base:]

            # -------------------------------------------------------------
            # 利用 scale_factors 逆缩放，还原物理参数
            # -------------------------------------------------------------
            if data_mode == 'Combined Re-Im Data':
                idx = 0
                R_inf = mu_sub[idx] * scale_factors[idx]; idx += 1
                L_0 = (mu_sub[idx] * scale_factors[idx]) if self.p.use_L0 else 0.0
                if self.p.use_L0: idx += 1
                C_inv = (mu_sub[idx] * scale_factors[idx]) if self.p.use_C0 else 0.0
                
            elif data_mode == 'Re Data':
                R_inf = mu_sub[0]
                L_0 = 0.0; C_inv = 0.0

            else:  # Im Data
                idx = 0
                L_0 = (mu_sub[idx] * scale_factors[idx]) if self.p.use_L0 else 0.0
                if self.p.use_L0: idx += 1
                C_inv = (mu_sub[idx] * scale_factors[idx]) if self.p.use_C0 else 0.0
                
                drt_re_offset = (A_re_full[:, n_base_full:] @ gamma)[0]
                R_inf = max(float(np.real(Z_exp[0]) - drt_re_offset), 0.0)

            # 重构阻抗
            A_re_pure, A_im_pure, _, _ = eng.build_A_matrix(
                omega, tau_vec, d_ln_tau, self.p.use_L0, self.p.use_C0,
                use_rbf=use_rbf, basis_type=basis_type, rbf_shape=rbf_shape, rbf_val=rbf_val
            )
            mu_pure = np.concatenate([
                [R_inf],
                [L_0 / scales[1]] if self.p.use_L0 else [],
                [C_inv / scales[-1]] if self.p.use_C0 else [],
                gamma
            ])
            Z_fit = (A_re_pure @ mu_pure) + 1j * (A_im_pure @ mu_pure)

            # -------------------------------------------------------------
            # 置信区间完整算法 (恢复未删减的 KKT、Bootstrap 及贝叶斯后验)
            # -------------------------------------------------------------
            gamma_lower = gamma.copy()
            gamma_upper = gamma.copy()
            res_vector = b - A @ mu_sub
            sigma_sq = np.sum(res_vector**2) / max(len(b) - len(mu_sub), 1)

            if self.p.mode == 'Standard DRT':
                if self.p.ci_method == 'KKT Active Set':
                    self.log_msg.emit(">> 正在通过 KKT 条件筛选有效激活集并进行解析误差传播...")
                    max_gamma = np.max(gamma) if len(gamma) > 0 else 1.0
                    base_active = mu_sub[:n_base] > 1e-4 if n_base > 0 else np.array([], dtype=bool)
                    drt_active = mu_sub[n_base:] > (max_gamma * 0.01)
                    active_idx = np.concatenate([base_active, drt_active]) if n_base > 0 else drt_active
                    
                    if np.any(active_idx):
                        H_full = A.T @ A + lam_opt * L_penalty_final
                        if n_base > 0:
                            H_full[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
                        H_active = H_full[np.ix_(active_idx, active_idx)]
                        try:
                            cov_active = sigma_sq * np.linalg.inv(H_active + 1e-5 * np.eye(H_active.shape[0]))
                            std_mu = np.zeros_like(mu_sub)
                            std_mu[active_idx] = np.sqrt(np.maximum(np.diag(cov_active), 0))
                            gamma_std = std_mu[n_base:]
                            gamma_lower = np.clip(gamma - 1.96 * gamma_std, 0, None)
                            gamma_upper = gamma + 1.96 * gamma_std
                        except np.linalg.LinAlgError:
                            pass
                            
                elif self.p.ci_method == 'Bootstrap Residuals':
                    self.log_msg.emit(">> 正在执行蒙特卡洛残差重采样 Bootstrap 自举循环 (15次演批)...")
                    gamma_boot_list = []
                    H_base = A.T @ A + lam_opt * L_penalty_final
                    if n_base > 0:
                        H_base[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
                    
                    for boot_i in range(15):
                        b_boot = A @ mu_sub + np.random.choice(res_vector, size=len(b), replace=True)
                        f_boot = -2.0 * (A.T @ b_boot)
                        try:
                            mu_b = eng.solve_quadprog(2 * H_base, f_boot, n_base, N_tau)
                            gamma_boot_list.append(mu_b[n_base:])
                        except Exception:
                            gamma_boot_list.append(gamma.copy())
                            
                    gamma_boot_mat = np.array(gamma_boot_list)
                    gamma_std = np.std(gamma_boot_mat, axis=0)
                    gamma_lower = np.clip(gamma - 1.96 * gamma_std, 0, None)
                    gamma_upper = gamma + 1.96 * gamma_std

            elif self.p.mode == 'Bayesian DRT':
                if reg is not None and self.p.ci_method == 'Bayesian Posterior' and hasattr(reg, 'sigma_'):
                    self.log_msg.emit(">> 正在提取机器学习后验概率密度的协方差对角线方差...")
                    n_features = A.shape[1]
                    if reg.sigma_.shape[0] == n_features:
                        std_w = np.sqrt(np.maximum(np.diag(reg.sigma_), 0)) * scale_Z
                    else:
                        std_w = np.zeros(n_features)
                        active_mask = getattr(reg, 'lambda_', np.ones(n_features)) < getattr(reg, 'threshold_lambda', 1e4)
                        if np.sum(active_mask) == reg.sigma_.shape[0]:
                            std_w[active_mask] = np.sqrt(np.maximum(np.diag(reg.sigma_), 0)) * scale_Z
                        else:
                            active_mask = np.abs(reg.coef_) > 1e-10
                            if np.sum(active_mask) == reg.sigma_.shape[0]:
                                std_w[active_mask] = np.sqrt(np.maximum(np.diag(reg.sigma_), 0)) * scale_Z
                    
                    gamma_std = std_w[n_base:]
                    gamma_lower = np.clip(gamma - 1.96 * gamma_std, 0, None)
                    gamma_upper = gamma + 1.96 * gamma_std

            result_pack = {
                'tau_vec': tau_vec, 'gamma': gamma, 
                'gamma_lower': gamma_lower, 'gamma_upper': gamma_upper, 
                'R_inf': R_inf, 'L_0': L_0, 'C_inv': C_inv, 'Z_fit': Z_fit
            }
            self.result_ready.emit(result_pack)
            l0_str = f", L0: {L_0*1e6:.3f} μH" if self.p.use_L0 else ""
            self.log_msg.emit(f"✅ 解卷积完毕。欧姆内阻 R_inf: {R_inf:.3f} Ω{l0_str}")
        except Exception as e:
            self.error.emit(f"全局解卷积计算阻断: {str(e)}")
        finally:
            self.finished.emit()


class PeakDeconvWorker(BaseWorker):
    """支持 Pseudo-Voigt 峰形的高精度分峰解卷积工作器"""
    result_ready = pyqtSignal(dict)

    def __init__(self, data_state, num_peaks: int, mode: str, manual_taus_str: str = ""):
        super().__init__()
        self.data = data_state
        self.num_peaks = max(1, int(num_peaks))
        self.mode = mode
        self.manual_taus_str = manual_taus_str

    def run(self):
        try:
            tau = self.data.tau_vec
            gamma = self.data.gamma
            if tau is None or gamma is None:
                raise ValueError("缺失 DRT 数据，无法进行分峰解卷积。")

            self.log_msg.emit(f"执行多重 Pseudo-Voigt 峰形解卷积 ({self.num_peaks} 峰, 模式: {self.mode})...")
            ln_tau = np.log(tau)
            max_gamma = float(np.max(gamma)) if len(gamma) > 0 else 1.0
            
            p0 = []
            bounds_lower = []
            bounds_upper = []

            init_mus = []
            if self.mode == 'Manual Init' and self.manual_taus_str.strip():
                try:
                    raw_taus = [float(x.strip()) for x in self.manual_taus_str.replace(';', ',').split(',') if x.strip()]
                    raw_taus = [t for t in raw_taus if t > 0]
                    if len(raw_taus) > 0:
                        init_mus = [np.log(t) for t in raw_taus[:self.num_peaks]]
                        self.num_peaks = len(init_mus)
                except Exception as e:
                    init_mus = []

            if not init_mus:
                min_dist = max(1, len(gamma) // (self.num_peaks * 3))
                peaks, _ = find_peaks(gamma, height=max_gamma * 0.02, distance=min_dist, prominence=max_gamma * 0.01)
                
                if len(peaks) >= self.num_peaks:
                    sorted_peaks = sorted(peaks, key=lambda p: gamma[p], reverse=True)[:self.num_peaks]
                    init_mus = sorted([ln_tau[p] for p in sorted_peaks])
                else:
                    active_mask = gamma > (max_gamma * 0.03)
                    ln_min = ln_tau[active_mask].min() if np.any(active_mask) else (ln_tau.min() + 0.5)
                    ln_max = ln_tau[active_mask].max() if np.any(active_mask) else (ln_tau.max() - 0.5)

                    existing_mus = [ln_tau[p] for p in peaks]
                    needed = self.num_peaks - len(existing_mus)
                    supplementary_mus = np.linspace(ln_min, ln_max, needed + 2)[1:-1].tolist()
                    init_mus = sorted(existing_mus + supplementary_mus)

            ln_span = ln_tau.max() - ln_tau.min()
            d_ln = (ln_tau[1] - ln_tau[0]) if len(ln_tau) > 1 else 0.1

            for mu in init_mus:
                closest_idx = np.argmin(np.abs(ln_tau - mu))
                amp_est = float(gamma[closest_idx])
                
                amp_init = max(amp_est, max_gamma * 0.1)
                sigma_init = max(0.5, d_ln * 3.0)
                eta_init = 0.25
                
                p0.extend([amp_init, float(mu), sigma_init, eta_init])
                bounds_lower.extend([0.0, ln_tau.min() - 0.5, 0.05, 0.0])
                bounds_upper.extend([max(max_gamma * 2.5, amp_init * 2.0, 10.0), ln_tau.max() + 0.5, max(ln_span * 0.5, 3.0), 1.0])

            p0 = np.array(p0)
            bounds = (np.array(bounds_lower), np.array(bounds_upper))

            try:
                popt, _ = curve_fit(
                    multi_pseudo_voigt, ln_tau, gamma, 
                    p0=p0, bounds=bounds, 
                    method='trf', maxfev=6000, 
                    ftol=1e-5, xtol=1e-5
                )
            except Exception as fit_err:
                self.log_msg.emit(f"⚠️ 拟合未完全收敛 ({fit_err})，采用初始估计输出。")
                popt = p0

            peak_params = popt.reshape(-1, 4)
            peak_params = peak_params[np.argsort(peak_params[:, 1])]

            gamma_peaks = np.zeros((len(tau), len(peak_params)))
            for i in range(len(peak_params)):
                amp, mu, sigma, eta = peak_params[i]
                gamma_peaks[:, i] = pseudo_voigt_func(ln_tau, amp, mu, sigma, eta)

            gamma_peak_sum = np.sum(gamma_peaks, axis=1)

            self.log_msg.emit(f"✅ 成功完成 {len(peak_params)} 峰 Pseudo-Voigt 拟合。各峰时间常数 τ (s): " + 
                              ", ".join([f"{np.exp(p[1]):.2e}" for p in peak_params]))

            self.result_ready.emit({
                'gamma_peaks': gamma_peaks,
                'gamma_peak_sum': gamma_peak_sum,
                'peak_params': peak_params
            })
        except Exception as e:
            self.error.emit(f"分峰解卷积失败: {str(e)}")
        finally:
            self.finished.emit()


class KKWorker(BaseWorker):
    """
    自适应数据源的 Kramers-Kronig 依从性与模型一致性校验工作器
    """
    result_ready = pyqtSignal(dict)

    def __init__(self, data_state, params=None):
        super().__init__()
        self.data = data_state
        self.p = params

    def run(self):
        try:
            freq = self.data.freq
            Z_exp = self.data.Z_exp
            if freq is None or Z_exp is None:
                raise ValueError("缺失 EIS 实验数据，无法进行 K-K 检验。")

            data_mode = getattr(self.p, 'data_used', 'Combined Re-Im Data') if self.p else 'Combined Re-Im Data'
            self.log_msg.emit(f"正在依据当前数据源 [{data_mode}] 执行物理自洽性 K-K 检验...")

            Z_fit = self.data.Z_fit
            if Z_fit is None:
                raise ValueError("请先执行 2. Run Global Inversion 获取反演结果后再运行 K-K 检验！")

            delta_re = np.real(Z_exp) - np.real(Z_fit)
            delta_im = np.imag(Z_exp) - np.imag(Z_fit)

            self.log_msg.emit(f"✅ K-K 检验完毕 ({data_mode})。")
            self.result_ready.emit({
                'KK_res_re': delta_re,
                'KK_res_im': delta_im
            })
        except Exception as e:
            self.error.emit(f"K-K 校验计算失败: {str(e)}")
        finally:
            self.finished.emit()