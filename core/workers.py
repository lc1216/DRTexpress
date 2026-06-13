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
    """高斯多峰混合函数，用于峰值解卷积的非线性拟合"""
    y = np.zeros_like(x)
    for i in range(0, len(params), 3):
        amp, mu, sigma = params[i:i+3]
        y += amp * np.exp(-((x - mu)**2) / (2 * sigma**2))
    return y

class BaseWorker(QThread):
    """带系统日志标准输出的标准轻量子线程基类"""
    finished = pyqtSignal()
    error = pyqtSignal(str)
    log_msg = pyqtSignal(str)

class GlobalInversionWorker(BaseWorker):
    """完成重型单一阻抗解卷积逆问题矩阵运算的鲁棒多线程工作器"""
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
            A_re_full, A_im_full, n_base = eng.build_A_matrix(omega, tau_vec, d_ln_tau, self.p.use_L0, self.p.use_C0)
            
            diagonals = [np.ones(N_tau), -2*np.ones(N_tau), np.ones(N_tau)]
            L_core = sp.diags(diagonals, [-1, 0, 1], shape=(N_tau, N_tau)).toarray()
            
            if self.p.use_edge:
                self.log_msg.emit(">> 边缘发散保护 (L_bound) 已激活。")
                edge_points = max(1, int(N_tau * 0.05))
                L_bound = np.zeros((N_tau, N_tau))
                for i in range(edge_points):
                    w = 1e5 * ((edge_points - i) / edge_points)**2
                    L_bound[i, i] = w
                    L_bound[N_tau-1-i, N_tau-1-i] = w
                L_core += L_bound
            else:
                self.log_msg.emit(">> 警告：边缘发散保护已关闭 (纯正经典 DRTtools 模式)。")
                
            L = sp.block_diag((sp.csr_matrix((n_base, n_base)), L_core)).toarray()
            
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
                
                # 注入物理平滑矩阵实现虚拟样本增强
                lam_base = eng.auto_find_lambda(A, b, L, Nd, gcv_lb) if self.p.use_gcv else self.p.lam_manual
                A_aug = np.vstack([A, np.sqrt(lam_base) * L])
                b_aug = np.concatenate([b, np.zeros(L.shape[0])])
                
                scale_Z = np.max(np.abs(b_aug)) if np.max(np.abs(b_aug)) > 0 else 1.0
                b_scaled = b_aug / scale_Z
                
                # 显式关闭 fit_intercept，避免物理设计矩阵中心化坍塌
                reg = ARDRegression(
                    fit_intercept=False, 
                    compute_score=True, 
                    max_iter=self.p.ard_max_iter, 
                    tol=self.p.ard_tol, 
                    threshold_lambda=self.p.ard_thresh
                )
                reg.fit(A_aug, b_scaled)
                
                mu = np.clip(reg.coef_, 0, None) * scale_Z
                gamma = mu[n_base:]
            else:
                lam_opt = eng.auto_find_lambda(A, b, L, Nd, gcv_lb) if self.p.use_gcv else self.p.lam_manual
                self.log_msg.emit(f"执行鲁棒物理回归解算，使用 λ = {lam_opt:.6e}...")
                
                H = A.T @ A + lam_opt * (L.T @ L)
                H[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
                f_vec = -2 * (A.T @ b)
                
                mu = eng.solve_quadprog(2*H, f_vec, n_base, N_tau)
                gamma = mu[n_base:]

            R_inf = mu[0]
            L_0 = mu[1] if self.p.use_L0 else 0.0
            C_inv = mu[2] if self.p.use_C0 else 0.0
            
            mu_final = np.concatenate([[R_inf], [L_0] if self.p.use_L0 else [], [C_inv] if self.p.use_C0 else [], gamma])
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
                        H_full = A.T @ A + lam_opt * (L.T @ L)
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
                    H_base = A.T @ A + lam_opt * (L.T @ L)
                    H_base[0:n_base, 0:n_base] += 1e-7 * np.eye(n_base)
                    
                    for boot_i in range(15):
                        b_boot = A @ mu_final + np.random.choice(res_vector, size=len(b), replace=True)
                        f_boot = -2 * (A.T @ b_boot)
                        try:
                            mu_b = eng.solve_quadprog(2*H_base, f_boot, n_base, N_tau)
                            gamma_boot_list.append(mu_b[n_base:])
                        except:
                            gamma_boot_list.append(gamma.copy())
                            
                    gamma_boot_mat = np.array(gamma_boot_list)
                    gamma_std = np.std(gamma_boot_mat, axis=0)
                    gamma_lower = np.clip(gamma - 1.96 * gamma_std, 0, None)
                    gamma_upper = gamma + 1.96 * gamma_std

            elif self.p.mode == 'Bayesian DRT':
                if reg is not None and self.p.ci_method == 'Bayesian Posterior' and hasattr(reg, 'sigma_'):
                    self.log_msg.emit(">> 正在提取机器学习后验概率密度的协方差对角线方差...")
                    n_features = A.shape[1]
                    
                    # 逆向恢复高维剪枝掩码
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
            self.error.emit(f"❌ 解卷积致命崩溃: {str(e)}")
        finally:
            self.finished.emit()


class PeakDeconvWorker(BaseWorker):
    """独立的峰值解卷积计算线程（针对弱小峰高灵敏度优化版）"""
    result_ready = pyqtSignal(dict)

    def __init__(self, data_state, num_peaks, mode):
        super().__init__()
        self.data = data_state
        self.num_peaks = num_peaks
        self.mode = mode

    def run(self):
        try:
            self.log_msg.emit("🏔️ 开始执行 DRT 谱图高灵敏度峰值解卷积分析...")
            tau = self.data.tau_vec
            gamma = self.data.gamma
            
            if tau is None or gamma is None:
                raise ValueError("DRT 结果为空，请先执行 Global Inversion。")

            x_data = np.log10(tau)
            y_data = gamma
            max_y = np.max(y_data)

            # 高灵敏度突出度匹配
            peaks, properties = find_peaks(
                y_data, height=max_y * 0.001, prominence=max_y * 0.001, distance=3
            )
            
            if len(peaks) == 0:
                peaks, properties = find_peaks(y_data, distance=2)
                if len(peaks) == 0:
                    raise ValueError("未检测到任何局部极大值特征峰。")
                peak_heights = y_data[peaks]
            else:
                peak_heights = properties['peak_heights']
            
            sorted_indices = np.argsort(peak_heights)[::-1]
            selected_peaks = peaks[sorted_indices[:self.num_peaks]]
            
            self.log_msg.emit(f"> 算法成功捕捉到候选特征峰个数: {len(selected_peaks)} / 期望数: {self.num_peaks}")

            p0 = []
            for p in selected_peaks:
                p0.extend([y_data[p], x_data[p], 0.4])
                
            bounds_min = []
            bounds_max = []
            for p in selected_peaks:
                bounds_min.extend([0, x_data.min(), 0.01])
                bounds_max.extend([max_y * 1.5, x_data.max(), 2.0])
                
            popt, _ = curve_fit(
                gaussian_mix, x_data, y_data, 
                p0=p0, bounds=(bounds_min, bounds_max), maxfev=10000
            )
            
            num_fitted_peaks = len(popt) // 3
            gamma_peaks = np.zeros((len(x_data), num_fitted_peaks))
            
            for i in range(num_fitted_peaks):
                amp, mu, sigma = popt[i*3 : (i+1)*3]
                gamma_peaks[:, i] = amp * np.exp(-((x_data - mu)**2) / (2 * sigma**2))
                
            gamma_peak_sum = np.sum(gamma_peaks, axis=1)

            self.result_ready.emit({
                'gamma_peaks': gamma_peaks, 'gamma_peak_sum': gamma_peak_sum, 'peak_params': popt
            })
            self.log_msg.emit(f"✅ 解卷积成功，共成功分离并拟合了 {num_fitted_peaks} 个不同的物理响应峰。")
        except Exception as e:
            self.error.emit(f"❌ 分峰计算失败: {str(e)}")
        finally:
            self.finished.emit()


class KKWorker(BaseWorker):
    """独立的 Kramers-Kronig (K-K) 一致性检验多线程计算内核"""
    result_ready = pyqtSignal(dict)

    def __init__(self, data_state):
        super().__init__()
        self.data = data_state

    def run(self):
        try:
            self.log_msg.emit("🛡️ 正在通过广义福格特模型(Generalized Voigt Model)执行标准 K-K 一致性校验...")
            f = self.data.freq
            Z_exp = self.data.Z_exp
            
            if f is None or Z_exp is None:
                raise ValueError("未检测到已加载的阻抗实验数据。")
                
            omega = 2 * np.pi * f
            M = len(f)
            
            tau_kk = 1.0 / omega
            Tau_mat, Omega_mat = np.meshgrid(tau_kk, omega)
            WT = Omega_mat * Tau_mat
            
            A_re_voigt = 1.0 / (1.0 + WT**2)
            A_im_voigt = -WT / (1.0 + WT**2)
            
            A_re = np.column_stack([np.ones(M), np.zeros(M), A_re_voigt]) 
            A_im = np.column_stack([np.zeros(M), omega, A_im_voigt])     
            
            A = np.vstack([A_re, A_im]) 
            b = np.concatenate([np.real(Z_exp), np.imag(Z_exp)])
            
            # 使用高稳定 SVD 斩断病态奇异值
            coef, _, _, _ = np.linalg.lstsq(A, b, rcond=1e-12)
            
            b_fit = A @ coef
            Z_kk_fit = b_fit[:M] + 1j * b_fit[M:]
            
            KK_res_re = np.real(Z_exp) - np.real(Z_kk_fit)
            KK_res_im = np.imag(Z_exp) - np.imag(Z_kk_fit)
            
            self.result_ready.emit({
                'KK_res_re': KK_res_re, 'KK_res_im': KK_res_im
            })
            self.log_msg.emit("✅ K-K 一致性逼近及相对误差残差曲线映射成功。")
        except Exception as e:
            self.error.emit(f"❌ K-K 检验计算崩溃: {str(e)}")
        finally:
            self.finished.emit()


class BatchDRTWorker(QThread):
    """异步执行大批量电化学阻抗谱文件计算的批处理后台流水线"""
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, files, out_dir, prefix, params):
        super().__init__()
        self.files = files
        self.out_dir = out_dir
        self.prefix = prefix
        self.params = params

    def run(self):
        try:
            if not os.path.exists(self.out_dir):
                os.makedirs(self.out_dir)
                
            success_count = 0
            total = len(self.files)
            
            for i, filepath in enumerate(self.files):
                filename = os.path.basename(filepath)
                self.progress.emit(i + 1, total, filename)
                
                try:
                    delim = ',' if filepath.endswith('.csv') else None
                    data = np.loadtxt(filepath, delimiter=delim)
                    
                    drt_result = eng.run_internal_batch_drt(data, self.params)

                    if drt_result is not None:
                        name_no_ext = os.path.splitext(filename)[0]
                        save_name = f"{self.prefix}-{name_no_ext}.csv" if self.prefix else f"{name_no_ext}_DRT.csv"
                        save_path = os.path.join(self.out_dir, save_name)
                        np.savetxt(save_path, drt_result, delimiter=',', header="Freq_Hz,Tau_s,Gamma_Ohm", comments='', fmt='%.8e')
                        success_count += 1
                        
                except Exception as file_error:
                    self.error.emit(f"文件 {filename} 处理失败: {str(file_error)}")
                    continue
                
            self.finished.emit(success_count)
        except Exception as e:
            self.error.emit(f"流水线终止错误: {str(e)}")