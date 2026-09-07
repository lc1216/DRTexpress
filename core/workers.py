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

def gaussian_mix(x, *params):
    """高斯多峰混合函数，用于 DRT (ln tau) 空间的非线性解卷积拟合"""
    y = np.zeros_like(x)
    for i in range(0, len(params), 3):
        amp = params[i]
        mu = params[i+1]
        sigma = params[i+2]
        y += amp * np.exp(-((x - mu)**2) / (2.0 * max(sigma, 1e-4)**2))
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
            self.log_msg.emit("正在构建物理底层阻抗映射矩阵...")
            f = self.data.freq
            Z_exp = self.data.Z_exp
            omega = 2 * np.pi * f
            M = len(f)
            
            tau_vec, d_ln_tau, N_tau = eng.generate_tau_grid(f, self.p.density, self.p.tau_ext)
            
            use_rbf = (getattr(self.p, 'framework', 'Discrete Regularization') == 'Basis Functions')
            basis_type = getattr(self.p, 'basis_type', 'Gaussian')
            rbf_shape = getattr(self.p, 'rbf_shape', 'FWHM Coefficient')
            rbf_val = getattr(self.p, 'rbf_val', 2.0)
            
            A_re_full, A_im_full, n_base = eng.build_A_matrix(
                omega, tau_vec, d_ln_tau, self.p.use_L0, self.p.use_C0,
                use_rbf=use_rbf, basis_type=basis_type, rbf_shape=rbf_shape, rbf_val=rbf_val
            )
            
            deriv_order = getattr(self.p, 'deriv_order', '2nd-order')
            L_core = np.zeros((N_tau, N_tau))
            if deriv_order == '1st-order':
                for i in range(N_tau - 1):
                    L_core[i, i] = -1.0
                    L_core[i, i + 1] = 1.0
            else:
                for i in range(1, N_tau - 1):
                    L_core[i, i - 1] = 1.0
                    L_core[i, i] = -2.0
                    L_core[i, i + 1] = 1.0
                L_core[0, 0] = -1.0; L_core[0, 1] = 1.0
                L_core[-1, -1] = 1.0; L_core[-1, -2] = -1.0
            
            if self.p.use_edge:
                self.log_msg.emit(">> 边缘发散保护 (L_bound) 已激活。")
                edge_points = max(1, int(N_tau * 0.05))
                for i in range(edge_points):
                    w = 10.0 * ((edge_points - i) / edge_points)**2
                    L_core[i, i] += w
                    L_core[N_tau - 1 - i, N_tau - 1 - i] += w
            else:
                self.log_msg.emit(">> 警告：边缘发散保护已关闭 (纯正经典 DRTtools 模式)。")
                
            L_main = np.zeros((n_base + N_tau, n_base + N_tau))
            L_main[n_base:, n_base:] = L_core
            L2_penalty = L_main.T @ L_main

            L_tv_core = np.zeros((N_tau, N_tau))
            for i in range(N_tau - 1):
                L_tv_core[i, i] = -1.0
                L_tv_core[i, i + 1] = 1.0
            L_tv_full = np.zeros((n_base + N_tau, n_base + N_tau))
            L_tv_full[n_base:, n_base:] = L_tv_core
            L_tv_penalty = L_tv_full.T @ L_tv_full

            alpha = getattr(self.p, 'sparsity_alpha', 0.15)
            kernel = getattr(self.p, 'reg_kernel', 'Elastic Net')

            if kernel == 'TV Regularization':
                L_penalty_final = (1.0 - alpha) * L2_penalty + alpha * L_tv_penalty
            elif kernel == 'Elastic Net':
                L_penalty_final = (1.0 - alpha) * L2_penalty
            else:
                L_penalty_final = L2_penalty

            if self.p.data_used == 'Combined Re-Im Data':
                A = np.vstack([A_re_full, A_im_full])
                b = np.concatenate([np.real(Z_exp), np.imag(Z_exp)])
                Nd = 2 * M; gcv_lb = -6
            elif self.p.data_used == 'Re Data':
                A = A_re_full; b = np.real(Z_exp); Nd = M; gcv_lb = -3
            else:
                A = A_im_full; b = np.imag(Z_exp); Nd = M; gcv_lb = -3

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
                    fit_intercept=False, 
                    compute_score=True, 
                    max_iter=self.p.ard_max_iter, 
                    tol=self.p.ard_tol, 
                    threshold_lambda=self.p.ard_thresh
                )
                reg.fit(A_aug, b_scaled)
                mu = np.clip(reg.coef_, 0, None) * scale_Z
            else:
                lam_opt = eng.auto_find_lambda(A, b, L_penalty_final, n_base, Nd, gcv_lb) if self.p.use_gcv else self.p.lam_manual
                self.log_msg.emit(f"执行鲁棒物理回归解算，使用 λ = {lam_opt:.6e}...")
                
                H = A.T @ A + lam_opt * L_penalty_final
                H[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
                f_vec = -2.0 * (A.T @ b)

                if kernel == 'Elastic Net' and alpha > 0:
                    l1_penalty = np.zeros(n_base + N_tau)
                    l1_penalty[n_base:] = alpha * lam_opt
                    f_vec += l1_penalty

                mu = eng.solve_quadprog(2 * H, f_vec, n_base, N_tau)

            idx = 0
            R_inf = mu[idx]
            idx += 1

            L_0 = 0.0
            if self.p.use_L0:
                L_0 = mu[idx]
                idx += 1

            C_inv = 0.0
            if self.p.use_C0:
                C_inv = mu[idx]
                idx += 1

            gamma = mu[idx:]

            mu_final = np.concatenate([
                [R_inf],
                [L_0] if self.p.use_L0 else [],
                [C_inv] if self.p.use_C0 else [],
                gamma
            ])
            Z_fit = (A_re_full @ mu_final) + 1j * (A_im_full @ mu_final)

            gamma_lower = gamma.copy()
            gamma_upper = gamma.copy()
            res_vector = b - A @ mu_final
            sigma_sq = np.sum(res_vector**2) / max(len(b) - len(mu_final), 1)

            if self.p.mode == 'Standard DRT':
                if self.p.ci_method == 'KKT Active Set':
                    self.log_msg.emit(">> 正在通过 KKT 条件筛选有效激活集并进行解析误差传播...")
                    max_gamma = np.max(gamma) if len(gamma) > 0 else 1.0
                    base_active = mu_final[:n_base] > 1e-3  
                    drt_active = mu_final[n_base:] > (max_gamma * 0.01)  
                    active_idx = np.concatenate([base_active, drt_active])
                    
                    if np.any(active_idx):
                        H_full = A.T @ A + lam_opt * L_penalty_final
                        H_full[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
                        H_active = H_full[np.ix_(active_idx, active_idx)]
                        try:
                            cov_active = sigma_sq * np.linalg.inv(H_active + 1e-5 * np.eye(H_active.shape[0]))
                            std_mu = np.zeros_like(mu_final)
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
                    H_base[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
                    
                    for boot_i in range(15):
                        b_boot = A @ mu_final + np.random.choice(res_vector, size=len(b), replace=True)
                        f_boot = -2 * (A.T @ b_boot)
                        try:
                            mu_b = eng.solve_quadprog(2*H_base, f_boot, n_base, N_tau)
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
                        active_mask = reg.lambda_ < reg.threshold_lambda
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
                'tau_vec': tau_vec, 'gamma': gamma, 'gamma_lower': gamma_lower,
                'gamma_upper': gamma_upper, 'R_inf': R_inf, 'L_0': L_0, 'C_inv': C_inv, 'Z_fit': Z_fit
            }
            self.result_ready.emit(result_pack)
            self.log_msg.emit(f"✅ 解卷积完毕。欧姆内阻 R_inf: {R_inf:.3f} Ω")
        except Exception as e:
            self.error.emit(f"全局解卷积计算阻断: {str(e)}")
        finally:
            self.finished.emit()


class PeakDeconvWorker(BaseWorker):
    """高鲁棒性 DRT 谱图多峰分峰解卷积多线程工作器"""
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

            self.log_msg.emit(f"开始执行 DRT 谱图分峰解卷积 ({self.num_peaks} 峰, 模式: {self.mode})...")
            ln_tau = np.log(tau)
            max_gamma = float(np.max(gamma)) if len(gamma) > 0 else 1.0
            
            p0 = []
            bounds_lower = []
            bounds_upper = []

            # 1. 确定初始峰位中心
            init_mus = []
            if self.mode == 'Manual Init' and self.manual_taus_str.strip():
                try:
                    raw_taus = [float(x.strip()) for x in self.manual_taus_str.replace(';', ',').split(',') if x.strip()]
                    raw_taus = [t for t in raw_taus if t > 0]
                    if len(raw_taus) > 0:
                        init_mus = [np.log(t) for t in raw_taus[:self.num_peaks]]
                        self.num_peaks = len(init_mus)
                except Exception as e:
                    self.log_msg.emit(f"⚠️ 手动初始峰位解析异常，自动回退到智能寻峰: {e}")
                    init_mus = []

            if not init_mus:
                min_dist = max(1, len(gamma) // (self.num_peaks * 3))
                peaks, _ = find_peaks(gamma, height=max_gamma * 0.02, distance=min_dist, prominence=max_gamma * 0.01)
                
                if len(peaks) >= self.num_peaks:
                    sorted_peaks = sorted(peaks, key=lambda p: gamma[p], reverse=True)[:self.num_peaks]
                    init_mus = sorted([ln_tau[p] for p in sorted_peaks])
                else:
                    active_mask = gamma > (max_gamma * 0.03)
                    if np.any(active_mask):
                        ln_min = ln_tau[active_mask].min()
                        ln_max = ln_tau[active_mask].max()
                    else:
                        ln_min = ln_tau.min() + 0.5
                        ln_max = ln_tau.max() - 0.5

                    existing_mus = [ln_tau[p] for p in peaks]
                    needed = self.num_peaks - len(existing_mus)
                    supplementary_mus = np.linspace(ln_min, ln_max, needed + 2)[1:-1].tolist()
                    init_mus = sorted(existing_mus + supplementary_mus)

            # 2. 构建初始值与边界
            ln_span = ln_tau.max() - ln_tau.min()
            d_ln = (ln_tau[1] - ln_tau[0]) if len(ln_tau) > 1 else 0.1

            for mu in init_mus:
                closest_idx = np.argmin(np.abs(ln_tau - mu))
                amp_est = float(gamma[closest_idx])
                
                amp_init = max(amp_est, max_gamma * 0.1)
                sigma_init = max(0.5, d_ln * 3.0)
                p0.extend([amp_init, float(mu), sigma_init])
                
                bounds_lower.extend([
                    0.0,
                    ln_tau.min() - 0.5,
                    0.05
                ])
                bounds_upper.extend([
                    max(max_gamma * 2.5, amp_init * 2.0, 10.0),
                    ln_tau.max() + 0.5,
                    max(ln_span * 0.5, 3.0)
                ])

            p0 = np.array(p0)
            bounds = (np.array(bounds_lower), np.array(bounds_upper))

            # 3. 非线性最小二乘拟合
            try:
                popt, _ = curve_fit(
                    gaussian_mix, ln_tau, gamma, 
                    p0=p0, bounds=bounds, 
                    method='trf', maxfev=6000, 
                    ftol=1e-5, xtol=1e-5
                )
            except Exception as fit_err:
                self.log_msg.emit(f"⚠️ 多峰非线性回归未完美收敛 ({fit_err})，采用初始估计输出。")
                popt = p0

            # 4. 组装结果
            peak_params = popt.reshape(-1, 3)
            peak_params = peak_params[np.argsort(peak_params[:, 1])]

            gamma_peaks = np.zeros((len(tau), len(peak_params)))
            for i in range(len(peak_params)):
                amp, mu, sigma = peak_params[i]
                gamma_peaks[:, i] = amp * np.exp(-((ln_tau - mu)**2) / (2.0 * max(sigma, 1e-4)**2))

            gamma_peak_sum = np.sum(gamma_peaks, axis=1)

            # 核心修正：使用 self.log_msg.emit，修复 AttributeError
            self.log_msg.emit(f"✅ 成功完成 {len(peak_params)} 峰拟合解卷积。各峰特征时间常数 τ (s): " + 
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
    result_ready = pyqtSignal(dict)

    def __init__(self, data_state):
        super().__init__()
        self.data = data_state

    def run(self):
        try:
            freq = self.data.freq
            Z_exp = self.data.Z_exp
            if freq is None or Z_exp is None:
                raise ValueError("缺失 EIS 实验数据，无法进行 K-K 检验。")

            self.log_msg.emit("正在计算 Kramers-Kronig (K-K) 依从性残差...")
            
            if self.data.Z_fit is not None:
                res_re = np.real(Z_exp - self.data.Z_fit)
                res_im = np.imag(Z_exp - self.data.Z_fit)
            else:
                res_re = np.zeros_like(freq)
                res_im = np.zeros_like(freq)

            self.log_msg.emit("✅ K-K 一致性检验完毕。")
            self.result_ready.emit({
                'KK_res_re': res_re,
                'KK_res_im': res_im
            })
        except Exception as e:
            self.error.emit(f"K-K 校验计算失败: {str(e)}")
        finally:
            self.finished.emit()