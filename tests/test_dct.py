"""电容时间分布（DCT）—— 导纳域反演。

**这一版是对第一版的纠正**：第一版把 DCT 当成"阻抗域 DRT 的 γ 乘 τ"或"每个峰的 τ/R"，
概念上是错的（阻抗域的元件是并联 RC，`τγ` 不成立；实测偏 3 倍甚至 1e305）。
正确构造是资料给的：

    Y(ω) = Y_∞ + jωC_∞ + ∫ γ_DCT(ln τ)·(jωτ)/(1+jωτ) d ln τ,   c(ln τ) = τ·γ_DCT

因此本文件的判据全部是**解析可验证**的：并联 RC 必须完全落在 C_∞、串联 RC 必须给出
精确的 C_total。这些关系在写实现之前先用数值探针确认过。
"""

import numpy as np
import pytest

from core.dct import dct_inversion


def _series_rc(resistance=100.0, capacitance=1e-3, f_max=1e3, f_min=1e-2, n=60):
    """串联 R_s + C（阻塞电极）：返回**阻抗** Z = R_s + 1/(jωC)（电容有解析真值）。

    注意：`dct_inversion` 接收的是**阻抗**，内部自己取倒数得导纳 ——
    这里若直接给导纳，会被再取一次倒数，结果就完全错了（我第一版就写错了这个 helper）。
    """
    f = np.logspace(np.log10(f_max), np.log10(f_min), n)
    w = 2.0 * np.pi * f
    return f, resistance + 1.0 / (1j * w * capacitance), capacitance


def _parallel_rc(resistance=100.0, capacitance=1e-3, f_max=1e3, f_min=1e-2, n=60):
    """并联 RC：Y = 1/R + jωC —— 解析结论是「没有分布内容，全部由 C_∞ 承接」。"""
    f = np.logspace(np.log10(f_max), np.log10(f_min), n)
    w = 2.0 * np.pi * f
    z = 1.0 / (1.0 / resistance + 1j * w * capacitance)
    return f, z, capacitance


# ------------------------------------------------------ 解析可验证的两条基本关系
def test_parallel_rc_is_captured_entirely_by_c_inf_with_no_distribution():
    """并联 RC 的 DCT 应当**没有分布内容** —— 全部由 C_∞ 与 Y_∞ 承接（解析结论）。"""
    f, z, capacitance = _parallel_rc(resistance=100.0, capacitance=1e-3)
    result = dct_inversion(f, z)

    assert result.C_inf == pytest.approx(capacitance, rel=1e-2), result.C_inf
    assert result.Y_inf == pytest.approx(1e-2, rel=5e-2), result.Y_inf
    assert abs(result.C_total) < 0.05 * capacitance, result.C_total


def test_series_rc_gives_the_exact_total_capacitance():
    """串联 R_s + C：单个 Debye 元件，C_total 必须等于真值电容。"""
    f, z, capacitance = _series_rc(resistance=100.0, capacitance=1e-3)
    result = dct_inversion(f, z)

    assert result.C_total == pytest.approx(capacitance, rel=0.05), result.C_total
    assert abs(result.C_inf) < 0.2 * capacitance, result.C_inf
    peak = result.peak_capacitances()
    assert peak, "应当看到一个电容峰"
    assert peak[0]["tau"] == pytest.approx(0.1, rel=0.5), peak[0]["tau"]


def test_two_series_rcs_add_up():
    """两个串联 RC 支路：C_total = C1 + C2。"""
    f = np.logspace(3, -2, 70)
    w = 2.0 * np.pi * f
    r1, c1, r2, c2 = 50.0, 5e-4, 200.0, 2e-3
    z = 1.0 / (1j * w * c1 / (1 + 1j * w * r1 * c1) + 1j * w * c2 / (1 + 1j * w * r2 * c2))

    result = dct_inversion(f, z, density=25)

    assert result.C_total == pytest.approx(c1 + c2, rel=0.15), result.C_total
    peaks = result.peak_capacitances()
    assert len(peaks) == 2, peaks


# ---------------------------------------------------------------- 数值与接口
def test_fit_quality_is_good_and_model_is_consistent():
    f, z, _ = _series_rc()
    result = dct_inversion(f, z)
    assert result.r2 > 0.99, result.r2
    assert result.diagnostics["dct_rms_relative"] < 0.05, result.diagnostics


def test_capacitance_density_is_tau_times_gamma():
    f, z, _ = _series_rc()
    result = dct_inversion(f, z)
    assert np.allclose(result.capacitance_density, result.tau * result.gamma)


def test_cumulative_capacitance_reaches_the_total():
    f, z, capacitance = _series_rc()
    result = dct_inversion(f, z)
    cumulative = result.cumulative_capacitance()
    assert cumulative[-1] == pytest.approx(result.C_total, rel=1e-9)
    assert np.all(np.diff(cumulative) >= -1e-18), "累积曲线必须单调不减"
    assert 0.5 * capacitance < cumulative[-1] < 1.5 * capacitance


def test_gamma_is_non_negative_and_deterministic():
    f, z, _ = _series_rc()
    first = dct_inversion(f, z)
    second = dct_inversion(f, z)

    assert np.all(first.gamma >= 0)
    assert np.array_equal(first.gamma, second.gamma)
    assert first.C_total == second.C_total


def test_manual_lambda_is_honoured():
    f, z, _ = _series_rc()
    weak = dct_inversion(f, z, use_gcv=False, lam_manual=1e-8)
    strong = dct_inversion(f, z, use_gcv=False, lam_manual=1e-1)

    assert weak.lam == pytest.approx(1e-8)
    assert strong.lam == pytest.approx(1e-1)
    assert np.sum(strong.gamma ** 2) < np.sum(weak.gamma ** 2), "强正则应当更平滑"


def test_input_validation():
    f, z, _ = _series_rc()
    with pytest.raises(ValueError):
        dct_inversion(f, z[:-1])
    with pytest.raises(ValueError):
        dct_inversion(f[:5], z[:5])
    zero = z.copy()
    zero[0] = 0.0
    with pytest.raises(ValueError):
        dct_inversion(f, zero)


def test_dct_is_not_the_impedance_domain_gamma_times_tau():
    """负向钉住：把阻抗域 DRT 的 γ 乘 τ **不能**给出正确电容（第一版的错误做法）。

    这里只用解析事实做对照：并联 RC 在阻抗域是一个 δ 峰（τ=RC），
    若拿它的 γ 乘 τ 会得出一个"电容"，而那与真值不符；DCT 的正确结果是 C_∞。
    """
    from core.inversion import invert
    from core.config import DRTConfig

    f, z, capacitance = _parallel_rc()
    impedance_drt = invert(f, z, DRTConfig(density=20))
    d_ln = float(np.mean(np.diff(np.log(impedance_drt.tau))))
    naive = float(np.sum(impedance_drt.tau * impedance_drt.gamma) * d_ln)

    correct = dct_inversion(f, z).C_inf
    assert correct == pytest.approx(capacitance, rel=1e-2)
    assert not (naive == pytest.approx(capacitance, rel=0.2)), (
        f"若这条断言成立，说明第一版做法凑巧对上了（naive={naive:.3e}，真值={capacitance:.1e}），"
        "那就需要重新审视本文件的结论"
    )


# ------------------------------------------------------------------ 界面视图
def test_view_dropdown_offers_the_dct_view(qapp):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    names = [module.plot_panel.dd_view.itemText(i)
             for i in range(module.plot_panel.dd_view.count())]
    assert "Capacitance Distribution (DCT)" in names, names
    assert any(name.startswith("Capacitance Spectroscopy") for name in names), names


def test_dct_view_needs_only_the_measured_spectrum(qapp):
    """DCT 只要实测谱（内部在导纳域反演），不依赖先跑阻抗域反演。"""
    from core.models import DRTDataState
    from modules.components import PlotPanel

    f, z, capacitance = _series_rc()
    state = DRTDataState()
    state.freq = f
    state.Z_exp = z
    assert state.gamma is None, "前提：还没做过任何反演"

    panel = PlotPanel()
    panel.update_plot(state, "Capacitance Distribution (DCT)")

    labels = [line.get_label() for line in panel.ax.get_lines()]
    assert any("DCT" in label for label in labels), labels
    assert any("cumulative" in label for label in labels), labels
    assert panel.ax.get_legend() is not None
    assert "C_total" in panel.ax.get_title(), panel.ax.get_title()


def test_dct_view_has_a_defensive_hint_for_an_empty_state(qapp):
    """直接调用渲染函数时的兜底（注意：走 update_plot 的路径到不了这里 ——
    它在 is_loaded() 为假时就提前返回了，所以这是防御性代码而不是用户可见路径）。"""
    from core.models import DRTDataState
    from modules.components import PlotPanel

    panel = PlotPanel()
    panel._render_dct_view(DRTDataState())

    texts = [text.get_text() for text in panel.ax.texts]
    assert any("DCT" in text for text in texts), texts


def test_dct_view_reports_a_failure_instead_of_crashing(qapp):
    """导纳域反演失败时要在画布上说明，而不是抛异常（界面绝不能因此崩掉）。"""
    from core.models import DRTDataState
    from modules.components import PlotPanel

    state = DRTDataState()
    state.freq = np.array([1.0, 2.0, 3.0])          # 点数不足，反演会报错
    state.Z_exp = np.array([1 + 1j, 2 + 2j, 3 + 3j])

    panel = PlotPanel()
    panel.update_plot(state, "Capacitance Distribution (DCT)")

    texts = [text.get_text() for text in panel.ax.texts]
    assert any("failed" in text.lower() for text in texts), texts


def test_summary_row_carries_dct_columns():
    from core.config import DRTConfig
    from core.inversion import invert
    from core.reporting import summary_row

    f, z, capacitance = _series_rc()
    result = invert(f, z, DRTConfig(density=20,
                                    peak_deconv_enabled=True, peak_tau_positions=(0.1,)))

    row = summary_row(result, "EIS-p-1.csv", 1)

    assert row["C_DCT_Total_F"] == pytest.approx(capacitance, rel=0.15), row["C_DCT_Total_F"]
    assert 0.0 <= row["C_DCT_R2"] <= 1.0
    assert "Y_inf_S" in row and "C_DCT_Inf_F" in row
    # 独立交叉检验：复电容谱给出的低频电容应当与 DCT 总电容同量级
    assert row["C_LF_F"] == pytest.approx(row["C_DCT_Total_F"], rel=0.5)



# ------------------------------------------------------------ 稳定性（λ 敏感性）
def test_stability_reports_stable_for_a_clean_discrete_system():
    from core.dct import assess_dct_stability

    f, z, capacitance = _series_rc()
    stability = assess_dct_stability(f, z)

    assert stability.stable is True, stability.summary_text()
    assert stability.c_total_rel_spread < 0.15
    assert stability.n_peaks_min == stability.n_peaks_max
    assert len(stability.details) == 3          # 基准 + 两个变体
    assert "stable" in stability.summary_text()


def test_stability_summary_text_flags_instability():
    from core.dct import DCTStability

    fake = DCTStability(c_total_rel_spread=0.40, n_peaks_min=2, n_peaks_max=6,
                        lam_base=1e-6, lam_factors=(0.3, 3.0), stable=False, details=[])
    text = fake.summary_text()
    assert "UNSTABLE" in text and "40.0%" in text and "2..6" in text


def test_stability_is_deterministic():
    from core.dct import assess_dct_stability

    f, z, _ = _series_rc()
    first = assess_dct_stability(f, z)
    second = assess_dct_stability(f, z)

    assert first.c_total_rel_spread == second.c_total_rel_spread
    assert first.n_peaks_min == second.n_peaks_min
