"""电容时间分布（DCT）。

关系式全部先用理想 RC 数值验证过（见 core/capacitance.py 的模块文档）：
* 复电容 `C* = 1/(jω(Z−R_s))`：减去串联电阻后低频端精确等于 C（不减则偏 9%）；
* 峰级 `C_peak = τ_peak / R_peak`（R 取该段积分面积）：理想 RC 下差 2.3%；
* 被否掉的做法（逐元件 τ/R、快速指标 −1/(ωZ'')）不在实现里，测试也不为它们背书。
"""

import numpy as np
import pytest

from core.capacitance import (
    capacitance_summary,
    complex_capacitance,
    detect_peaks,
    parallel_rc_peak_capacitances,
    total_peak_capacitance,
)
from core.config import DRTConfig
from core.inversion import invert


def _rc_spectrum(resistance=100.0, capacitance=1e-3, series=5.0,
                 f_max=1e3, f_min=1e-2, n=60):
    """理想 RC（并联）串联一个欧姆电阻 —— 电容有解析真值。"""
    tau = resistance * capacitance
    f = np.logspace(np.log10(f_max), np.log10(f_min), n)
    w = 2.0 * np.pi * f
    z = series + resistance / (1.0 + 1j * w * tau)
    return f, z, tau, capacitance


# ------------------------------------------------------------------ 复电容谱
def test_complex_capacitance_low_frequency_limit_equals_the_known_c():
    f, z, _, capacitance = _rc_spectrum()

    spectrum = complex_capacitance(f, z, series_resistance=5.0)

    assert spectrum.low_frequency_capacitance() == pytest.approx(capacitance, rel=1e-6)
    assert spectrum.freq[0] < spectrum.freq[-1], "应按频率升序返回，便于画图"
    assert np.allclose(spectrum.tau, 1.0 / (2.0 * np.pi * spectrum.freq))


def test_complex_capacitance_requires_subtracting_the_series_resistance():
    """不减串联电阻会被实部污染 —— 这是必须显式传参的原因（实测偏 9%）。"""
    f, z, _, capacitance = _rc_spectrum()

    without = complex_capacitance(f, z)
    with_series = complex_capacitance(f, z, series_resistance=5.0)

    assert without.low_frequency_capacitance() < 0.95 * capacitance
    assert with_series.low_frequency_capacitance() == pytest.approx(capacitance, rel=1e-6)


def test_complex_capacitance_agrees_with_the_analytic_parallel_rc():
    """并联 RC 的 C' 在整段频带内都等于 C（解析结论）。"""
    resistance, capacitance = 100.0, 1e-3
    f, z, tau, _ = _rc_spectrum(resistance=resistance, capacitance=capacitance, series=0.0,
                                f_max=1.0, f_min=1e-6, n=40)   # 远低于 1/tau 的频段

    spectrum = complex_capacitance(f, z)

    low_band = spectrum.freq < 0.2 / tau
    assert np.allclose(spectrum.c_real[low_band], capacitance, rtol=1e-6)


def test_complex_capacitance_validates_input():
    with pytest.raises(ValueError):
        complex_capacitance([1.0, 2.0], [1 + 1j])
    with pytest.raises(ValueError):
        complex_capacitance([], [])


# ------------------------------------------------------------------ 峰级电容
@pytest.mark.slow
def test_peak_capacitance_recovers_the_known_value():
    f, z, tau, capacitance = _rc_spectrum()
    result = invert(f, z, DRTConfig(density=40))

    peaks = parallel_rc_peak_capacitances(result.tau, result.gamma)

    assert len(peaks) == 1, [peak.tau for peak in peaks]
    assert peaks[0].tau == pytest.approx(tau, rel=0.1)
    assert peaks[0].resistance == pytest.approx(100.0, rel=0.05)
    assert peaks[0].capacitance == pytest.approx(capacitance, rel=0.05)


@pytest.mark.slow
def test_peak_capacitance_separates_two_processes():
    """两个 RC 分支（不同 R 与 C）应当各给一个电容，而不是混成一个。"""
    r1, c1, r2, c2 = 60.0, 2e-3, 200.0, 5e-5
    f = np.logspace(4, -3, 70)
    w = 2.0 * np.pi * f
    z = 5.0 + r1 / (1 + 1j * w * r1 * c1) + r2 / (1 + 1j * w * r2 * c2)
    result = invert(f, z, DRTConfig(density=40))

    peaks = parallel_rc_peak_capacitances(result.tau, result.gamma)

    assert len(peaks) == 2, [peak.tau for peak in peaks]
    # peak_capacitances 按 τ 升序返回：小 τ 的是 (r2, c2)=（0.01 s, 5e-5 F），大 τ 的是 (r1, c1)
    assert peaks[0].tau < peaks[1].tau
    assert peaks[0].capacitance == pytest.approx(c2, rel=0.25), peaks[0]
    assert peaks[1].capacitance == pytest.approx(c1, rel=0.35), peaks[1]


def test_peak_capacitances_ignore_elements_with_negligible_gamma():
    """逐元件 τ/R 会因 γ→0 爆掉；这里用分段面积，必须仍然有限。"""
    tau = np.logspace(-4, 2, 300)
    gamma = 50.0 * np.exp(-0.5 * ((np.log(tau) + 2.0) / 0.4) ** 2)
    gamma[0] = 0.0
    gamma[-1] = 1e-30

    peaks = parallel_rc_peak_capacitances(tau, gamma)

    assert peaks, "应当识别出那个峰"
    assert all(np.isfinite(peak.capacitance) and peak.capacitance > 0 for peak in peaks)
    assert total_peak_capacitance(peaks) < 1.0, "不应出现荒谬量级"


def test_detect_peaks_needs_enough_points():
    assert detect_peaks(np.array([1.0, 2.0]), np.array([1.0, 2.0])).size == 0
    assert parallel_rc_peak_capacitances(np.array([1.0]), np.array([1.0])) == []


# ------------------------------------------------------------------ 汇总摘录
@pytest.mark.slow
def test_capacitance_summary_reports_the_expected_fields():
    f, z, tau, capacitance = _rc_spectrum()
    result = invert(f, z, DRTConfig(density=40))

    summary = capacitance_summary(result)

    assert summary["C_LF_F"] == pytest.approx(capacitance, rel=0.05)
    assert summary["C_ParallelRC_Peak_1_F"] == pytest.approx(capacitance, rel=0.05)
    assert summary["Tau_C_ParallelRC_Peak_1_s"] == pytest.approx(tau, rel=0.15)
    assert summary["C_ParallelRC_Peaks_Sum_F"] == pytest.approx(summary["C_ParallelRC_Peak_1_F"], rel=1e-9)


def test_capacitance_summary_is_empty_for_missing_data():
    assert capacitance_summary(None) == {}


@pytest.mark.slow
def test_summary_row_carries_capacitance_columns():
    from core.reporting import summary_row

    f, z, tau, capacitance = _rc_spectrum()
    result = invert(f, z, DRTConfig(density=40,
                                    peak_deconv_enabled=True, peak_tau_positions=(tau,)))

    row = summary_row(result, "EIS-p-1.csv", 1)

    assert row["C_LF_F"] == pytest.approx(capacitance, rel=0.05)
    assert row["C_ParallelRC_Peak_1_F"] == pytest.approx(capacitance, rel=0.05)
    assert row["C_ParallelRC_Peaks_Sum_F"] > 0


@pytest.mark.slow
def test_marginalized_interval_does_not_break_capacitance_summary():
    """电容摘录不得依赖某种置信区间方法（否则换个 CI 就报错）。"""
    f, z, tau, capacitance = _rc_spectrum()
    result = invert(f, z, DRTConfig(density=30, ci_method="Bayesian Covariance"))

    summary = capacitance_summary(result)

    assert summary["C_LF_F"] == pytest.approx(capacitance, rel=0.05)


# ------------------------------------------------------------------ 界面视图
def test_view_dropdown_offers_the_capacitance_spectroscopy_view(qapp):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    names = [module.plot_panel.dd_view.itemText(i)
             for i in range(module.plot_panel.dd_view.count())]

    assert "Capacitance Spectroscopy (C'/C'')" in names, names


@pytest.mark.slow
def test_capacitance_spectroscopy_view_draws_both_curves(qapp):
    from core.models import DRTDataState
    from modules.components import PlotPanel

    f, z, tau, capacitance = _rc_spectrum()
    result = invert(f, z, DRTConfig(density=40))
    state = DRTDataState()
    state.freq = result.freq
    state.Z_exp = result.z_exp
    state.R_inf = result.R_inf
    state.tau_vec = result.tau
    state.gamma = result.gamma

    panel = PlotPanel()
    panel.update_plot(state, "Capacitance Spectroscopy (C'/C'')")

    labels = [line.get_label() for line in panel.ax.get_lines()]
    assert any(label.startswith("C'") for label in labels), labels
    assert any(label.startswith("C''") for label in labels), labels
    assert panel.ax.get_legend() is not None
    assert panel.ax.get_xlabel(), "坐标轴标签应当写明 τ = 1/(2πf)"


def test_capacitance_spectroscopy_view_hints_without_an_inversion(qapp):
    """已加载数据但还没反演时，应当给提示而不是画空图或报错。"""
    from core.models import DRTDataState
    from modules.components import PlotPanel

    f, z, _, _ = _rc_spectrum()
    state = DRTDataState()
    state.freq = f
    state.Z_exp = z

    panel = PlotPanel()
    panel.update_plot(state, "Capacitance Spectroscopy (C'/C'')")

    texts = [text.get_text() for text in panel.ax.texts]
    assert any("capacitance distribution" in text for text in texts), texts
