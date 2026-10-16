# core/workers.py
import threading

import numpy as np
from scipy.signal import find_peaks
from PyQt6.QtCore import QThread, pyqtSignal

from core.inversion import invert
from core.kk import lin_kk
from core.robustness import assess_peak_stability
from core.peaks import (
    DEFAULT_PEAK_MODEL,
    fit_peaks,
    multi_pseudo_voigt,
    pseudo_voigt_func,
    select_peak_count,
)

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
    """分峰解卷积：默认沿用经验伪 Voigt，可切换为 ZARC（Cole-Cole）物理核。

    峰形、初值策略、面积与误差都交给 core.peaks 统一处理；本类只负责线程与信号，
    并保持既有的输出契约（gamma_peaks / gamma_peak_sum / peak_params）。
    """

    result_ready = pyqtSignal(dict)

    def __init__(self, data_state, num_peaks: int, mode: str, manual_taus_str: str = "", config=None):
        super().__init__()
        self.data = data_state
        self.num_peaks = max(1, int(num_peaks))
        self.mode = mode
        self.manual_taus_str = manual_taus_str
        self.config = config
        self.model = getattr(config, "peak_model", None) or DEFAULT_PEAK_MODEL
        self.n_selection = getattr(config, "peak_n_selection", None) or "Manual"

    # ---------------------------------------------------------------- 初值
    def _seed_taus(self) -> list:
        tau = self.data.tau_vec
        gamma = self.data.gamma
        ln_tau = np.log(tau)
        max_gamma = float(np.max(gamma)) if len(gamma) > 0 else 1.0

        manual = []
        if self.mode == 'Manual Init' and self.manual_taus_str.strip():
            try:
                raw = [float(x.strip()) for x in self.manual_taus_str.replace(';', ',').split(',') if x.strip()]
                manual = [t for t in raw if t > 0][:self.num_peaks]
            except Exception:
                manual = []
        if manual:
            return manual

        min_dist = max(1, len(gamma) // (self.num_peaks * 3))
        peaks, _ = find_peaks(gamma, height=max_gamma * 0.02, distance=min_dist,
                              prominence=max_gamma * 0.01)
        if len(peaks) >= self.num_peaks:
            top = sorted(peaks, key=lambda p: gamma[p], reverse=True)[:self.num_peaks]
            return sorted(float(np.exp(ln_tau[p])) for p in top)

        active = gamma > (max_gamma * 0.03)
        ln_min = ln_tau[active].min() if np.any(active) else (ln_tau.min() + 0.5)
        ln_max = ln_tau[active].max() if np.any(active) else (ln_tau.max() - 0.5)
        existing = [ln_tau[p] for p in peaks]
        needed = self.num_peaks - len(existing)
        extra = np.linspace(ln_min, ln_max, needed + 2)[1:-1].tolist()
        return [float(np.exp(mu)) for mu in sorted(existing + extra)]

    def run(self):
        try:
            tau = self.data.tau_vec
            gamma = self.data.gamma
            if tau is None or gamma is None:
                raise ValueError("缺失 DRT 数据，无法进行分峰解卷积。")

            ln_tau = np.log(tau)
            seeds = self._seed_taus()
            if not seeds:
                raise ValueError("未能确定峰位初值。")

            if self.n_selection == "Auto (BIC)":
                upper = max(self.num_peaks, 5)
                candidates = tuple(range(1, upper + 1))
                self.log_msg.emit(
                    f"按 BIC 选择峰数（候选 1~{upper}，峰形: {self.model}）..."
                )
                fit, table = select_peak_count(ln_tau, gamma, model=self.model,
                                               counts=candidates, criterion="BIC", init_taus=seeds)
                for row in table:
                    self.log_msg.emit(
                        f"   n={row['n_peaks']}: R2={row['r2']:.6f}  AIC={row['aic']:.1f}  BIC={row['bic']:.1f}"
                    )
                self.num_peaks = fit.n_peaks
            else:
                self.log_msg.emit(f"执行 {self.num_peaks} 峰 {self.model} 解卷积（模式: {self.mode}）...")
                fit = fit_peaks(ln_tau, gamma, model=self.model, init_taus=seeds)

            if not fit.success:
                self.log_msg.emit(f"⚠️ {fit.message}，采用初值输出。")

            peak_params = fit.as_peak_param_matrix()
            gamma_peaks = np.column_stack([component.curve for component in fit.components])
            gamma_peak_sum = np.sum(gamma_peaks, axis=1)

            self.log_msg.emit(
                f"✅ {fit.n_peaks} 峰 {self.model} 拟合完成（R2={fit.r2:.6f}，BIC={fit.bic:.1f}）。"
                f"各峰 τ (s): " + ", ".join(f"{np.exp(p[1]):.2e}" for p in peak_params)
            )
            if self.model != DEFAULT_PEAK_MODEL and fit.components:
                alphas = ", ".join(f"{c.params.get('alpha', float('nan')):.3f}" for c in fit.components)
                self.log_msg.emit(f"   ZARC 指数 α: {alphas}（面积即各峰 R，∫γ dlnτ = R）")

            self.result_ready.emit({
                'gamma_peaks': gamma_peaks,
                'gamma_peak_sum': gamma_peak_sum,
                'peak_params': peak_params,
                'model': fit.model,
                'r2': fit.r2,
                'bic': fit.bic,
                'aic': fit.aic,
                'areas': [component.area for component in fit.components],
            })
        except Exception as e:
            self.error.emit(f"分峰解卷积失败: {str(e)}")
        finally:
            self.work_done.emit()



class RobustnessWorker(BaseWorker):
    """峰稳健性评估：在 (λ × 频段) 扰动网格上重跑反演，判断哪些峰经得起扰动。

    默认 9 次反演（约 3~5 秒），因此放在线程里跑，界面不冻结。
    """

    result_ready = pyqtSignal(object)

    def __init__(self, data_state, config=None):
        super().__init__()
        self.data = data_state
        self.config = config
        self._cancel_event = threading.Event()

    def cancel(self):
        """请求取消：在两次扰动运行之间生效，已算完的运行仍会用于统计。"""
        self._cancel_event.set()

    def run(self):
        try:
            freq = self.data.freq
            z_exp = self.data.Z_exp
            if freq is None or z_exp is None:
                raise ValueError("缺失实测谱数据，无法评估峰稳健性。")
            self.log_msg.emit("开始峰稳健性评估（λ × 频段 扰动网格，约 3~5 秒）...")
            report = assess_peak_stability(freq, z_exp, self.config or DRTConfig(),
                                           should_stop=self._cancel_event)
            for line in report.summary().splitlines():
                self.log_msg.emit(line)
            self.result_ready.emit(report)
        except Exception as exc:
            self.error.emit(f"峰稳健性评估失败: {exc}")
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