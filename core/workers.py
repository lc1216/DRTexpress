# core/workers.py
import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from PyQt6.QtCore import QThread, pyqtSignal

from core.inversion import invert
from core.kk import lin_kk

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
    # 注意：绝不要声明名为 finished 的信号。那会遮蔽 QThread.finished，
    # 使 Qt 的自动发射对 Python 侧连接彻底失效（实测），只能靠手动补发。
    # 完成一律发 work_done。
    work_done = pyqtSignal()
    error = pyqtSignal(str)
    log_msg = pyqtSignal(str)

class GlobalInversionWorker(BaseWorker):
    """单谱反演：把数据与配置交给唯一的 invert()，本类只负责线程与信号。"""

    result_ready = pyqtSignal(object)

    def __init__(self, data_state, config):
        super().__init__()
        self.data = data_state
        self.config = config

    def run(self):
        try:
            freq = self.data.freq
            z_exp = self.data.Z_exp
            if freq is None or z_exp is None or len(freq) == 0:
                raise ValueError("未加载 EIS 数据，无法反演。")

            cfg = self.config
            self.log_msg.emit(
                f"开始全局反演（数据源: {cfg.data_used}，框架: {cfg.framework}，模式: {cfg.mode}）..."
            )
            result = invert(freq, z_exp, cfg)

            quality = result.diagnostics
            self.log_msg.emit(
                f"执行鲁棒物理回归解算，使用 λ = {result.lam:.6e}；"
                f"残差 RMS = {quality['residual_rms']:.4g} Ω，R² = {quality['r2']:.6f}"
            )
            if result.n_points_dropped:
                self.log_msg.emit(
                    f"ℹ️ 频段裁剪丢弃 {result.n_points_dropped} 点，实际参与拟合 {result.n_points_used} 点。"
                )

            self.result_ready.emit(result)
            l0_str = f", L0: {result.L_0 * 1e6:.3f} μH" if cfg.use_L0 else ""
            self.log_msg.emit(f"✅ 解卷积完毕。欧姆内阻 R_inf: {result.R_inf:.3f} Ω{l0_str}")
        except Exception as e:
            self.error.emit(f"全局解卷积计算阻断: {str(e)}")
        finally:
            self.work_done.emit()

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
            self.work_done.emit()


class KKWorker(BaseWorker):
    """Lin-KK 依从性检验：只需要**实测谱**，不依赖任何 DRT 拟合结果。

    原实现算的是 `Z_exp − Z_fit`（实验 vs DRT 模型残差），那只能反映模型失配，
    无法验证因果性/线性/稳态性，却被当作 K-K 检验。
    """

    result_ready = pyqtSignal(object)

    def __init__(self, data_state, config=None):
        super().__init__()
        self.data = data_state
        self.config = config

    def run(self):
        try:
            freq = self.data.freq
            z_exp = self.data.Z_exp
            if freq is None or z_exp is None or len(freq) == 0:
                raise ValueError("缺失 EIS 实验数据，无法进行 K-K 检验。")

            config = self.config
            f_min = getattr(config, "f_min", None) if config else None
            f_max = getattr(config, "f_max", None) if config else None
            self.log_msg.emit(f"正在执行 Lin-KK 依从性检验（频段 {f_min} ~ {f_max} Hz）...")

            result = lin_kk(freq, z_exp, f_min=f_min, f_max=f_max)
            self.log_msg.emit(("✅ " if result.is_compliant else "⚠️ ") + result.verdict)
            if not result.is_compliant:
                self.log_msg.emit(
                    "   残差超阈通常意味着数据非因果 / 非线性 / 非稳态，或存在漂移、接线与量程问题。"
                )
            self.log_msg.emit(
                "   说明：Lin-KK 检验的是实虚部之间的内部一致性，不判断物理合理性"
                "（例如虚部整体反号仍可能通过）。"
            )

            fit_residual = None
            if self.data.Z_fit is not None:
                fit_residual = (
                    np.real(z_exp) - np.real(self.data.Z_fit),
                    np.imag(z_exp) - np.imag(self.data.Z_fit),
                )
            self.result_ready.emit({"kk": result, "fit_residual": fit_residual})
        except Exception as e:
            self.error.emit(f"K-K 校验计算失败: {str(e)}")
        finally:
            self.work_done.emit()