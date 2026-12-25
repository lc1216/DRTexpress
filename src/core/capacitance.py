# core/capacitance.py
"""电容时间分布（DCT）：从 EIS 得到电容及其随弛豫时间/频率的分布。

**所有关系式都先用理想 RC 数值验证过**（这一步很关键，见下）：

1. **复电容谱**（标准、无歧义）：`C*(ω) = 1 / (jω(Z(ω) − R_s))`，即
   `C' = −Z''/(ω|Z−R_s|²)`、`C'' = (Z'−R_s)/(ω|Z−R_s|²)`。
   **必须减去串联（欧姆）电阻**：实测理想 RC（R=100 Ω, C=1 mF, R_s=5 Ω）下，
   减去 R_s 后 `C'` 低频端 = 1.000000e-3 F（等于真值 C）；
   不减则 9.07e-4 F（偏 9%）。
2. **峰级电容**：把 DRT 曲线按局部极大分段，每段的积分面积是该弛豫过程的电阻 `R_peak`，
   其时间常数 `τ_peak`，于是该过程等效并联 RC 的电容 `C_peak = τ_peak / R_peak`。
   实测理想 RC：`R_peak=100.04 Ω`（真 100）、`τ_peak=0.0977 s`（真 0.1）、
   `C_peak=9.77e-4 F`（真 1e-3，差 2.3%）。

**被数值验证否掉、因此不提供的做法**（写在这里防止以后有人再加）：

* 逐元件 `C_i = τ_i / (γ_i·Δlnτ)`：密度取倒数不是密度。实测峰值处偏 3.4 倍，
  且非峰元件因 `γ_i→0` 给出 1e305 量级的荒谬值；
* 快速指标 `C ≈ −1/(ω_min·Z''(ω_min))`：实测给出 25.3 F（真值 1 mF），
  因为最低频处的虚部并不由电容支路主导。

诚实的范围：`C_peak` 是**每个弛豫过程各自**的等效并联电容，把它们相加只能说明
"各过程电容之和"，**不等于整电极的电容**；整电极的电容请看复电容谱的低频端 `C'`。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

DEFAULT_WINDOW_DECADES = 0.5
_PEAK_HEIGHT_FRACTION = 0.02
_PEAK_PROMINENCE_FRACTION = 0.01


@dataclass
class CapacitanceSpectrum:
    """复电容谱 C'(f)、C''(f)，以及对应的弛豫时间 τ = 1/(2πf)。"""

    freq: np.ndarray
    tau: np.ndarray
    c_real: np.ndarray
    c_imag: np.ndarray
    series_resistance: float = 0.0

    @property
    def c_magnitude(self) -> np.ndarray:
        return np.hypot(self.c_real, self.c_imag)

    def low_frequency_capacitance(self) -> float:
        """最低频处的 C'（经验指标；已减去串联电阻）。"""
        if self.freq.size == 0:
            return float("nan")
        return float(self.c_real[int(np.argmin(self.freq))])


@dataclass
class PeakCapacitance:
    tau: float
    resistance: float
    capacitance: float
    window: tuple = field(default_factory=tuple)


def complex_capacitance(freq, z_exp, series_resistance: float = 0.0) -> CapacitanceSpectrum:
    """由实测阻抗算复电容谱（按频率升序返回，便于画图）。"""
    freq = np.asarray(freq, dtype=float)
    z_exp = np.asarray(z_exp, dtype=complex)
    if freq.size != z_exp.size:
        raise ValueError(f"频率与阻抗长度不一致：{freq.size} vs {z_exp.size}")
    if freq.size == 0:
        raise ValueError("频率数组为空，无法计算电容谱")

    order = np.argsort(freq)
    freq, z_exp = freq[order], z_exp[order]
    omega = 2.0 * np.pi * freq
    corrected = z_exp - float(series_resistance)
    magnitude_sq = np.maximum(np.abs(corrected) ** 2, 1e-300)
    c_real = -corrected.imag / (omega * magnitude_sq)
    c_imag = corrected.real / (omega * magnitude_sq)
    return CapacitanceSpectrum(
        freq=freq, tau=1.0 / omega, c_real=c_real, c_imag=c_imag,
        series_resistance=float(series_resistance),
    )


def detect_peaks(tau, gamma):
    """在 DRT 曲线上找局部极大（与稳健性模块同一套判据）。"""
    tau = np.asarray(tau, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    if tau.size < 3:
        return np.array([], dtype=int)
    max_gamma = float(np.max(gamma)) if gamma.size else 1.0
    index, _ = find_peaks(
        gamma,
        height=max_gamma * _PEAK_HEIGHT_FRACTION,
        prominence=max_gamma * _PEAK_PROMINENCE_FRACTION,
        distance=max(1, tau.size // 30),
    )
    return index


def parallel_rc_peak_capacitances(tau, gamma, window_decades: float = DEFAULT_WINDOW_DECADES) -> list:
    """⚠️ **这不是 DCT**：这是把阻抗域 DRT 的每个峰当作一个等效**并联** RC 支路时，
    该支路的电容 C = τ/R（R 取该峰分段积分面积）。

    真正的电容时间分布请用 `core.dct.dct_inversion()`（导纳域反演）。
    本函数保留只为参考：并联 RC 支路确实有 C = τ/R 这个关系，
    但把不同峰的这些值相加**没有**"电极总电容"的含义。
    """
    tau = np.asarray(tau, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    ln_tau = np.log(tau)
    if tau.size < 2:
        return []
    d_ln = float(np.mean(np.diff(ln_tau)))
    window_ln = float(window_decades) * np.log(10.0)

    results = []
    for index in detect_peaks(tau, gamma):
        centre = ln_tau[index]
        inside = np.abs(ln_tau - centre) <= window_ln
        resistance = float(np.sum(gamma[inside]) * d_ln)
        if resistance <= 0:
            continue
        results.append(PeakCapacitance(
            tau=float(tau[index]), resistance=resistance,
            capacitance=float(tau[index] / resistance),
            window=(float(tau[inside].min()), float(tau[inside].max())),
        ))
    return sorted(results, key=lambda peak: peak.tau)


def total_peak_capacitance(peaks) -> float:
    """各过程电容之和（**注意**：这是"各过程之和"，不等于整电极电容）。"""
    return float(sum(peak.capacitance for peak in peaks))


def capacitance_summary(result, window_decades: float = DEFAULT_WINDOW_DECADES) -> dict:
    """给汇总表/日志用的电容摘要（缺少数据时返回空 dict，不抛异常）。"""
    if result is None:
        return {}
    summary = {}
    freq = getattr(result, "freq", None)
    z_exp = getattr(result, "z_exp", None)
    if freq is not None and z_exp is not None and len(freq) > 1:
        spectrum = complex_capacitance(freq, z_exp,
                                       series_resistance=float(getattr(result, "R_inf", 0.0) or 0.0))
        summary["C_LF_F"] = spectrum.low_frequency_capacitance()

    tau = getattr(result, "tau", None)
    gamma = getattr(result, "gamma", None)
    if tau is not None and gamma is not None:
        peaks = parallel_rc_peak_capacitances(tau, gamma, window_decades=window_decades)
        for order, peak in enumerate(peaks, start=1):
            # 命名带 ParallelRC 前缀，避免被当成 DCT 结果
            summary[f"C_ParallelRC_Peak_{order}_F"] = peak.capacitance
            summary[f"Tau_C_ParallelRC_Peak_{order}_s"] = peak.tau
        if peaks:
            summary["C_ParallelRC_Peaks_Sum_F"] = total_peak_capacitance(peaks)
    return summary
