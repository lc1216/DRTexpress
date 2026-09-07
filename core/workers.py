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
            f = self.data.freq
            Z_exp = self.data.Z_exp
            omega = 2 * np.pi * f
            M = len(f)
            
            tau_vec, d_ln_tau, N_tau = eng.generate_tau_grid(f, self.p.density, self.p.tau_ext)
            
            use_rbf = (getattr(self.p, 'framework', 'Discrete Regularization') == 'Basis Functions')
            basis_type = getattr(self.p, 'basis_type', 'Gaussian')
            rbf_shape = getattr(self.p, 'rbf_shape', 'FWHM Coefficient')
            rbf_val = getattr(self.p, 'rbf_val', 2.0)
            
            A_re_full, A_im_full, n_base_full = eng.build_A_matrix(
                omega, tau_vec, d_ln_tau, self.p.use_L0, self.p.use_C0,
                use_rbf=use_rbf, basis_type=basis_type, rbf_shape=rbf_shape, rbf_val=rbf_val
            )

            # 基础平滑差分算子 (N_tau x N_tau)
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

            L2_penalty_core = L_core.T @ L_core

            L_tv_core = np.zeros((N_tau, N_tau))
            for i in range(N_tau - 1):
                L_tv_core[i, i] = -1.0
                L_tv_core[i, i + 1] = 1.0
            L_tv_penalty_core = L_tv_core.T @ L_tv_core

            alpha = getattr(self.p, 'sparsity_alpha', 0.15)
            kernel = getattr(self.p, 'reg_kernel', 'Elastic Net')

            if kernel == 'TV Regularization':
                L_drt_penalty = (1.0 - alpha) * L2_penalty_core + alpha * L_tv_penalty_core
            elif kernel == 'Elastic Net':
                L_drt_penalty = (1.0 - alpha) * L2_penalty_core
            else:
                L_drt_penalty = L2_penalty_core

            # -------------------------------------------------------------
            # 核心分支：按 Data Source 动态构建严谨的物理求解子空间
            # -------------------------------------------------------------
            data_mode = getattr(self.p, 'data_used', 'Combined Re-Im Data')
            self.log_ready = self.log_msg  # 兼容保护

            if data_mode == 'Combined Re-Im Data':
                self.log_msg.emit("模式: 联合实部与虚部数据 (Combined Re-Im) 全局优化...")
                A = np.vstack([A_re_full, A_im_full])
                b = np.concatenate([np.real(Z_exp), np.imag(Z_exp)])
                n_base = n_base_full
                Nd = 2 * M
                gcv_lb = -6

            elif data_mode == 'Re Data':
                self.log_msg.emit("模式: 仅使用实部数据 (Re Data) 独立反演...")
                # 实部不包含纯虚数的 L0 和 C0，只保留 R_inf 这一列基底
                A_drt = A_re_full[:, n_base_full:]
                A_rinf = np.ones((M, 1))
                A = np.hstack([A_rinf, A_drt])
                b = np.real(Z_exp)
                n_base = 1  # 只有 R_inf
                Nd = M
                gcv_lb = -4

            else:  # Im Data
                self.log_msg.emit("模式: 仅使用虚部数据 (Im Data) 独立反演 (自动剥离纯阻项 R_inf)...")
                # 虚部不包含实数 R_inf，基底仅保留 L0 和 C0 (若用户勾选)
                A_drt = A_im_full[:, n_base_full:]
                cols_base = []
                if self.p.use_L0:
                    cols_base.append(omega.reshape(-1, 1))
                if self.p.use_C0:
                    cols_base.append((-1.0 / omega).reshape(-1, 1))
                
                if cols_base:
                    A_base_im = np.hstack(cols_base)
                    A = np.hstack([A_base_im, A_drt])
                    n_base = len(cols_base)
                else:
                    A = A_drt
                    n_base = 0
                
                b = np.imag(Z_exp)
                Nd = M
                gcv_lb = -5

            # 组装对应的全尺寸正则化惩罚方阵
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
                    fit_intercept=False, 
                    compute_score=True, 
                    max_iter=self.p.ard_max_iter, 
                    tol=self.p.ard_tol, 
                    threshold_lambda=self.p.ard_thresh
                )
                reg.fit(A_aug, b_scaled)
                mu_sub = np.clip(reg.coef_, 0, None) * scale_Z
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

            # -------------------------------------------------------------
            # 结果解包与全局阻抗重建 (Z_fit)
            # -------------------------------------------------------------
            gamma = mu_sub[n_base:]

            if data_mode == 'Combined Re-Im Data':
                idx = 0
                R_inf = mu_sub[idx]; idx += 1
                L_0 = mu_sub[idx] if self.p.use_L0 else 0.0
                if self.p.use_L0: idx += 1
                C_inv = mu_sub[idx] if self.p.use_C0 else 0.0
                
            elif data_mode == 'Re Data':
                R_inf = mu_sub[0]
                L_0 = 0.0
                C_inv = 0.0

            else:  # Im Data
                # 虚部无法直接求解 R_inf，由实验实部高频截距自然补偿对齐
                idx = 0
                L_0 = mu_sub[idx] if self.p.use_L0 else 0.0
                if self.p.use_L0: idx += 1
                C_inv = mu_sub[idx] if self.p.use_C0 else 0.0
                
                # 计算 DRT 展开在超高频贡献的实部，减去后得到真实的物理欧姆内阻
                drt_re_offset = (A_re_full[:, n_base_full:] @ gamma)[0]
                R_inf = max(float(np.real(Z_exp[0]) - drt_re_offset), 0.0)

            # 重构完整的模型预测阻抗
            mu_full = np.concatenate([
                [R_inf],
                [L_0] if self.p.use_L0 else [],
                [C_inv] if self.p.use_C0 else [],
                gamma
            ])
            Z_fit = (A_re_full @ mu_full) + 1j * (A_im_full @ mu_full)

            gamma_lower = gamma.copy()
            gamma_upper = gamma.copy()

            result_pack = {
                'tau_vec': tau_vec, 'gamma': gamma, 'gamma_lower': gamma_lower,
                'gamma_upper': gamma_upper, 'R_inf': R_inf, 'L_0': L_0, 'C_inv': C_inv, 'Z_fit': Z_fit
            }
            self.result_ready.emit(result_pack)
            self.log_msg.emit(f"✅ 解卷积完毕。欧姆内阻 R_inf: {R_inf:.3f} Ω, 数据源: {data_mode}")
        except Exception as e:
            self.error.emit(f"全局解卷积计算阻断: {str(e)}")
        finally:
            self.finished.emit()


class PeakDeconvWorker(BaseWorker):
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

            peak_params = popt.reshape(-1, 3)
            peak_params = peak_params[np.argsort(peak_params[:, 1])]

            gamma_peaks = np.zeros((len(tau), len(peak_params)))
            for i in range(len(peak_params)):
                amp, mu, sigma = peak_params[i]
                gamma_peaks[:, i] = amp * np.exp(-((ln_tau - mu)**2) / (2.0 * max(sigma, 1e-4)**2))

            gamma_peak_sum = np.sum(gamma_peaks, axis=1)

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
    """
    自适应数据源的 Kramers-Kronig 依从性与模型一致性校验工作器：
    - Im Data: 检验基于虚部提取的 DRT 对实部的跨域预测自洽性
    - Re Data: 检验基于实部提取的 DRT 对虚部的跨域预测自洽性
    - Combined: 检验联合优化的物理因果性残差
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

            omega = 2.0 * np.pi * freq
            M = len(freq)

            # 获取当前反演得到的 DRT 分布与物理参数
            gamma = self.data.gamma
            tau_vec = self.data.tau_vec
            Z_fit = self.data.Z_fit

            if gamma is None or tau_vec is None:
                raise ValueError("请先执行 2. Run Global Inversion 获取反演结果后再运行 K-K 检验！")

            d_ln_tau = np.log(tau_vec[1]) - np.log(tau_vec[0])
            A_re_full, A_im_full, n_base_full = eng.build_A_matrix(
                omega, tau_vec, d_ln_tau, 
                use_L=getattr(self.p, 'use_L0', False) if self.p else False,
                use_C=getattr(self.p, 'use_C0', False) if self.p else False
            )

            # -------------------------------------------------------------
            # 根据不同的数据源计算针对性的物理跨域与拟合残差
            # -------------------------------------------------------------
            if data_mode == 'Im Data':
                # 虚部拟合视角：模型完全由虚部决定，重点检验其对实部的独立预测能力
                self.log_msg.emit(">> 计算纯虚部模型对实验实部的跨域预测偏差 (Cross-Prediction Re)...")
                # 虚部拟合本身的残差
                delta_im = np.imag(Z_exp) - np.imag(Z_fit)
                # 跨域实部偏差：实部实验值 - 虚部反演 DRT 预测出的实部曲线
                delta_re = np.real(Z_exp) - np.real(Z_fit)

            elif data_mode == 'Re Data':
                # 实部拟合视角：模型完全由实部决定，重点检验其对虚部的独立预测能力
                self.log_msg.emit(">> 计算纯实部模型对实验虚部的跨域预测偏差 (Cross-Prediction Im)...")
                delta_re = np.real(Z_exp) - np.real(Z_fit)
                delta_im = np.imag(Z_exp) - np.imag(Z_fit)

            else:  # Combined Re-Im Data
                self.log_msg.emit(">> 计算实虚联合优化的 Kramers-Kronig 因果残差...")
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