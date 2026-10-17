"""第二片：峰稳健性 / 假峰判据。

目的：回答"这个峰是真的吗"。单次反演给出的峰里，有些只是噪声/正则化在某个 λ 与频段
下的产物；把 λ 与频段扰动一圈后消失的峰，就应该被判为**非稳健**。

分两层测：
* 判据层（`assess_stability_from_runs`，纯函数）：直接喂参考 γ 与各次运行的 γ，
  逐步验证"存活率 / 峰位漂移 / 面积离散"三条判据，以及不同 τ 网格的插值对齐。
* 集成层（`assess_peak_stability`）：张成 (λ × 频段) 网格重跑反演，
  在合成谱上验证"真峰留下、假峰标出"，以及确定性与运行的配置记账。
"""

import numpy as np
import pytest

from core.config import DRTConfig
from core.robustness import assess_peak_stability, assess_stability_from_runs


# ------------------------------------------------------------------ 构造工具
def _peak(ln_tau, centre, sigma, amplitude):
    return amplitude * np.exp(-0.5 * ((ln_tau - centre) / sigma) ** 2)


def _reference_gamma(centres=(-6.9, -2.3, 0.5), amplitudes=(100.0, 200.0, 40.0),
                     sigmas=(0.30, 0.40, 0.25), n=260):
    ln_tau = np.linspace(-9.0, 3.0, n)
    gamma = np.zeros_like(ln_tau)
    for centre, amplitude, sigma in zip(centres, amplitudes, sigmas):
        gamma += _peak(ln_tau, centre, sigma, amplitude)
    return np.exp(ln_tau), gamma


def _run_gamma(ln_tau, centres, amplitudes, sigmas):
    gamma = np.zeros_like(ln_tau)
    for centre, amplitude, sigma in zip(centres, amplitudes, sigmas):
        gamma += _peak(ln_tau, centre, sigma, amplitude)
    return gamma


def _runs_with_third_peak_missing(nine=True):
    """9 次运行：第 1、2 峰始终在（幅度 ±10%），第 3 峰只在前 2 次出现。"""
    ln_tau = np.linspace(-9.0, 3.0, 260)
    runs = []
    for index in range(9):
        amplitudes = [100.0 * (1 + 0.05 * ((-1) ** index)), 200.0 * (1 - 0.05 * index / 9)]
        centres, sigmas = [-6.9, -2.3], [0.30, 0.40]
        if index < 2:                      # 只有 2/9 次能看到第三峰
            centres, sigmas = centres + [0.5], sigmas + [0.25]
            amplitudes = amplitudes + [40.0]
        runs.append((np.exp(ln_tau), _run_gamma(ln_tau, centres, amplitudes, sigmas)))
    return runs


# ------------------------------------------------------------------ 判据层
def test_robust_peaks_survive_and_fragile_peak_is_flagged():
    tau, gamma = _reference_gamma()
    report = assess_stability_from_runs(tau, gamma, _runs_with_third_peak_missing())

    assert report.runs == 9
    assert len(report.peaks) == 3
    robust_taus = sorted(peak.tau for peak in report.robust_peaks())
    fragile_taus = sorted(peak.tau for peak in report.fragile_peaks())

    assert robust_taus == pytest.approx([np.exp(-6.9), np.exp(-2.3)], rel=0.05), robust_taus
    assert len(fragile_taus) == 1 and fragile_taus[0] == pytest.approx(np.exp(0.5), rel=0.05)
    assert report.fragile_peaks()[0].survival < 0.5, report.fragile_peaks()[0].survival
    assert any("存活率" in reason for reason in report.fragile_peaks()[0].reasons)


def test_peak_that_shifts_beyond_tolerance_is_flagged():
    """峰一直在，但位置随配置漂移超过容差 —— 也该判为不稳健。

    注意单位：容差是**十年**，而 ln τ 的漂移要除以 ln10 换算。
    这里让峰在 ±0.5 十年之间来回（≈±1.15 ln τ），容差 0.3 十年 → 必须被判出。
    """
    tau, gamma = _reference_gamma(centres=(-2.3,), amplitudes=(200.0,), sigmas=(0.40,))
    ln_tau = np.linspace(-9.0, 3.0, 260)
    runs = [(np.exp(ln_tau),
             _run_gamma(ln_tau, [-2.3 + (-1) ** i * 1.15], [200.0], [0.40]))
            for i in range(9)]

    report = assess_stability_from_runs(tau, gamma, runs, shift_tolerance_decades=0.3)

    assert len(report.fragile_peaks()) == 1
    fragile = report.fragile_peaks()[0]
    assert fragile.tau_spread_decades == pytest.approx(0.5, rel=0.1), fragile.tau_spread_decades
    assert any("峰位漂移" in reason for reason in fragile.reasons)


def test_area_range_reflects_amplitude_perturbation():
    tau, gamma = _reference_gamma(centres=(-2.3,), amplitudes=(200.0,), sigmas=(0.40,))
    ln_tau = np.linspace(-9.0, 3.0, 260)
    runs = [(np.exp(ln_tau), _run_gamma(ln_tau, [-2.3], [200.0 * factor], [0.40]))
            for factor in np.linspace(1.0, 2.0, 9)]

    report = assess_stability_from_runs(tau, gamma, runs)
    peak = report.peaks[0]
    low, high = peak.area_range
    assert high / low == pytest.approx(2.0, rel=0.15), (low, high)


def test_runs_on_a_different_tau_grid_are_interpolated():
    """各次运行的 τ 网格长度不同（改频段就会这样），必须先对齐到参考网格。"""
    tau, gamma = _reference_gamma()
    coarse = np.linspace(-9.0, 3.0, 97)
    runs = [(np.exp(coarse),
             _run_gamma(coarse, [-6.9, -2.3], [100.0, 200.0], [0.30, 0.40]))
            for _ in range(9)]

    report = assess_stability_from_runs(tau, gamma, runs, survival_threshold=0.6)

    assert report.runs == 9
    assert len(report.peaks) == 3, "粗网格运行不应改变参考峰的数量"
    assert len(report.robust_peaks()) == 2
    assert len(report.fragile_peaks()) == 1


def test_summary_mentions_both_lists():
    tau, gamma = _reference_gamma()
    report = assess_stability_from_runs(tau, gamma, _runs_with_third_peak_missing())

    text = report.summary()
    assert "稳健" in text and "非稳健" in text
    assert "τ=" in text
    assert len(text.splitlines()) >= 3


def test_report_survives_a_failed_run():
    """某次反演失败时不能整体崩掉，要如实计数。"""
    tau, gamma = _reference_gamma()
    runs = _runs_with_third_peak_missing()
    runs[3] = (runs[3][0], np.full_like(runs[3][1], np.nan))

    report = assess_stability_from_runs(tau, gamma, runs)

    assert report.runs_used == 8, report.runs_used
    assert report.runs_failed == 1


# ------------------------------------------------------------------ 集成层
def _spectrum(taus=(1e-4, 1e-2), resistances=(80.0, 150.0), n=45, noise=0.001, seed=3):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1j * w * 5e-7
    for tau, resistance in zip(taus, resistances):
        Z = Z + 1.0 / (1.0 / resistance + 1j * w * tau)
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z * (1.0 + noise * rng.standard_normal(Z.shape))
    return f, Z


@pytest.mark.slow
def test_two_clean_peaks_are_both_robust():
    f, Z = _spectrum()
    report = assess_peak_stability(f, Z, DRTConfig())

    assert report.runs == 9, "默认应当是 3 个 λ 因子 × 3 个频段因子"
    assert report.runs_failed == 0
    assert len(report.peaks) >= 1
    assert len(report.robust_peaks()) >= 1, report.summary()
    # 两个真峰应当都能活下来
    assert len(report.robust_peaks()) == len(report.peaks), report.summary()


def test_single_rc_spectrum_yields_no_false_peaks():
    """单 RC：只能有一个峰，且不该出现"非稳健峰"。"""
    f, Z = _spectrum(taus=(1e-2,), resistances=(200.0,))
    report = assess_peak_stability(f, Z, DRTConfig())

    assert len(report.peaks) == 1, report.summary()
    assert not report.fragile_peaks(), report.summary()


def test_assessment_records_the_configuration_grid():
    f, Z = _spectrum()
    report = assess_peak_stability(f, Z, DRTConfig(),
                                   lambda_factors=(0.5, 2.0), band_factors=(1.0, 1.4))

    assert report.runs == 4
    assert tuple(report.lambda_factors) == (0.5, 2.0)
    assert tuple(report.band_factors) == (1.0, 1.4)


def test_assessment_is_deterministic():
    f, Z = _spectrum()
    first = assess_peak_stability(f, Z, DRTConfig(), lambda_factors=(1.0,), band_factors=(1.0,))
    second = assess_peak_stability(f, Z, DRTConfig(), lambda_factors=(1.0,), band_factors=(1.0,))

    assert len(first.peaks) == len(second.peaks)
    for left, right in zip(first.peaks, second.peaks):
        assert left.tau == right.tau
        assert left.area_median == pytest.approx(right.area_median, rel=1e-12)
        assert left.survival == right.survival


# ------------------------------------------------------------------ 接线层
@pytest.mark.slow
def test_robustness_worker_emits_a_report_and_logs_summary(qapp):
    from core.models import DRTDataState
    from core.workers import RobustnessWorker

    f, Z = _spectrum()
    state = DRTDataState()
    state.freq = f
    state.Z_exp = Z

    payload, logs, errors = [], [], []
    worker = RobustnessWorker(state, DRTConfig(lambda_factors=(1.0,), band_factors=(1.0,))
                              if False else DRTConfig())
    worker.result_ready.connect(payload.append)
    worker.log_msg.connect(logs.append)
    worker.error.connect(errors.append)
    worker.run()

    assert not errors, errors
    assert len(payload) == 1 and payload[0].runs == 9
    assert any("稳健" in message for message in logs), logs


def test_robustness_worker_reports_missing_data(qapp):
    from core.models import DRTDataState
    from core.workers import RobustnessWorker

    errors = []
    worker = RobustnessWorker(DRTDataState(), DRTConfig())
    worker.error.connect(errors.append)
    worker.run()

    assert errors and "实测谱" in errors[0], errors


def test_robustness_button_exists_and_is_gated_by_results(qapp):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    panel = module.ctrl_panel
    assert hasattr(panel, "btn_assess_robustness")
    assert hasattr(panel, "assess_robustness_requested")
    assert not panel.btn_assess_robustness.isEnabled(), "没有结果时不应可点"
    panel.enable_post_processing(True)
    assert panel.btn_assess_robustness.isEnabled()


@pytest.mark.slow
def test_cli_robustness_adds_stability_columns(tmp_workdir):
    """命令行批量时能把"哪些谱的峰不可信"直接筛出来。"""
    import pandas as pd

    import drtcli

    f = np.logspace(5, -2, 45)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 80.0 + 1j * w * 1e-4) + 1.0 / (1.0 / 150.0 + 1j * w * 1e-2)
    source = tmp_workdir / "EIS-p-1.csv"
    np.savetxt(source, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    template = tmp_workdir / "Template_Parameters.txt"
    DRTConfig().to_file(template)
    out_dir = tmp_workdir / "out"

    code = drtcli.main(["invert", "--config", str(template), "--input", str(source),
                        "--output", str(out_dir), "--quiet", "--robustness"])

    assert code == drtcli.EXIT_OK
    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    for column in ("Robust_Peaks", "Fragile_Peaks", "Min_Peak_Survival", "Peak_Stability_Note"):
        assert column in summary.columns, (column, list(summary.columns))
    assert int(summary["Robust_Peaks"].iloc[0]) >= 1
    assert int(summary["Fragile_Peaks"].iloc[0]) == 0
    assert 0.0 <= float(summary["Min_Peak_Survival"].iloc[0]) <= 1.0


def test_session_files_record_the_run_without_robustness_columns(tmp_workdir):
    """没有 --robustness 时汇总表不应凭空多出稳健性列（保持既有契约）。"""
    import pandas as pd

    import drtcli

    f = np.logspace(5, -2, 45)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 80.0 + 1j * w * 1e-4)
    source = tmp_workdir / "EIS-p-1.csv"
    np.savetxt(source, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    template = tmp_workdir / "Template_Parameters.txt"
    DRTConfig().to_file(template)
    out_dir = tmp_workdir / "out"

    assert drtcli.main(["invert", "--config", str(template), "--input", str(source),
                        "--output", str(out_dir), "--quiet"]) == drtcli.EXIT_OK
    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    assert "Fragile_Peaks" not in summary.columns
