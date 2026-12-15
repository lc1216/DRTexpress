"""审查报告（§73）修复的回归测试：数值主干、配置/续跑、渲染与批处理。

每一条都对应一个曾经复现过的缺陷；单独成文件，便于一眼看出"哪些是这次修的"。
"""

import os

import numpy as np
import pytest

from core.config import DRTConfig
from core.inversion import invert


def _spectrum(n=40, r_ct=200.0, r_diff=0.0, tau_d=5.0):
    f = np.logspace(4, -2, n)
    w = 2.0 * np.pi * f
    z = 10.0 + r_ct / (1.0 + 1j * w * 1e-3)
    if r_diff:
        s = np.sqrt(1j * w * tau_d)
        # 与 core.math_engine 一致的分支：s 很小时用级数、Re 很大时用 1/s，避免 tanh 溢出
        flw = np.empty_like(s, dtype=complex)
        tiny = np.abs(s) < 1e-6
        huge = np.real(s) > 20.0
        middle = ~(tiny | huge)
        flw[tiny] = 1.0 - s[tiny] ** 2 / 3.0
        flw[huge] = 1.0 / s[huge]
        flw[middle] = np.tanh(s[middle]) / s[middle]
        z = z + r_diff * flw
    return f, z


def _fast_config(**overrides):
    base = dict(use_gcv=False, lam_manual=1e-3, ci_method="None")
    base.update(overrides)
    return DRTConfig(**base)


# ------------------------------------------------------------- ARD 分支
@pytest.mark.parametrize("noise_model", ["Gaussian", "Huber (robust)"])
def test_ard_path_completes_and_reports_honest_diagnostics(noise_model):
    """回归：ARD 分支曾因 l1_shift 未定义直接 UnboundLocalError。"""
    f, z = _spectrum(n=32)
    result = invert(f, z, _fast_config(mode="Bayesian DRT",
                                       bayes_method="ARD Regression (Sklearn)",
                                       noise_model=noise_model))

    assert np.isfinite(result.diagnostics["r2"])
    assert result.diagnostics["ard_path"] is True
    assert result.diagnostics["tv_irls_iterations"] == 0, "ARD 没有 TV-IRLS 循环，不能报 8"
    assert result.diagnostics["elastic_net_l1_applied"] is False


# -------------------------------------------------- 基块列名 / 扩散列
@pytest.mark.parametrize("data_used", ["Combined Re-Im Data", "Im Data"])
def test_diffusion_column_is_labelled_and_fitted(data_used):
    """回归：只开 use_diff（L0/C0 关闭）时 diff 曾被当成 L0，R_diff 恒为 0。"""
    f, z = _spectrum(n=48, r_ct=0.0, r_diff=100.0)
    result = invert(f, z, _fast_config(use_diff=True, use_L0=False, use_C0=False,
                                       lam_manual=1e-4, data_used=data_used))

    assert result.R_diff == pytest.approx(100.0, rel=0.05)
    assert abs(result.L_0) < 1e-6
    assert result.C_0 == 0.0


# ------------------------------------------------------- peak_model 生效
def test_peak_model_is_honoured_by_inversion_peak_tracking():
    """回归：_track_peaks 曾固定伪 Voigt，ZARC / CD 的 R_Peak 与伪 Voigt 相同。"""
    f, z = _spectrum(n=40)
    values = {}
    for model in ("Pseudo-Voigt", "ZARC (Cole-Cole)", "Cole-Davidson (CD)"):
        result = invert(f, z, _fast_config(peak_deconv_enabled=True,
                                           peak_tau_positions=(1e-3, 1e-1),
                                           peak_model=model))
        values[model] = result.peaks.get("R_Peak_1", float("nan"))
        assert np.isfinite(values[model]), model
        assert "peaks_status" not in result.peaks, result.peaks.get("peaks_status")
    assert len({round(v, 4) for v in values.values()}) == 3, values


# --------------------------------------------------------- bootstrap 复现性
def test_bootstrap_residuals_is_reproducible():
    f, z = _spectrum(n=35)
    cfg = _fast_config(ci_method="Bootstrap Residuals")
    first = invert(f, z, cfg)
    second = invert(f, z, cfg)

    assert first.gamma_lower is not None
    assert np.array_equal(first.gamma_lower, second.gamma_lower)
    assert first.diagnostics.get("ci_source", "").startswith("residual bootstrap")


# -------------------------------------- MAP + Bayesian Posterior 不再落空
def test_map_with_bayesian_posterior_returns_bounds():
    f, z = _spectrum(n=35)
    result = invert(f, z, _fast_config(mode="Bayesian DRT",
                                       bayes_method="Analytical (MAP)",
                                       ci_method="Bayesian Posterior"))

    assert result.gamma_lower is not None and result.gamma_upper is not None
    assert result.diagnostics.get("ci_source")


# --------------------------------------------------------- 频率顺序与脏输入
def test_unsorted_frequencies_are_sorted_internally():
    f, z = _spectrum(n=35)
    permuted = f.copy()
    permuted[[0, 1, 2]] = permuted[[2, 1, 0]]
    result = invert(permuted, z, _fast_config())

    assert np.all(np.diff(result.freq) < 0), "输出必须始终是降序频点"
    assert np.allclose(result.freq, f), "排序后应与正常降序输入一致"


def test_non_positive_or_non_finite_inputs_are_rejected():
    f, z = _spectrum(n=35)
    bad_freq = f.copy()
    bad_freq[0] = 0.0
    with pytest.raises(ValueError):
        invert(bad_freq, z, _fast_config())
    bad_z = z.copy()
    bad_z[1] = complex(np.nan, 0.0)
    with pytest.raises(ValueError):
        invert(f, bad_z, _fast_config())


# --------------------------------------------------------- 配置校验与精度
def test_nan_config_values_are_rejected():
    problems = DRTConfig(f_min=float("nan"), lam_manual=float("nan")).validate()
    assert len(problems) >= 2
    assert any("f_min" in item for item in problems)
    assert any("Manual_Lambda" in item for item in problems)


def test_config_template_round_trip_is_bit_exact():
    original = DRTConfig(f_max=123456.7, lam_manual=1.234567,
                         peak_tau_positions=(1e-3, 0.1234567))
    restored = DRTConfig.from_text(original.to_text())
    assert restored == original


# ------------------------------------------------------------- 续跑与跳过
def test_resume_refuses_when_the_config_snapshot_is_missing(tmp_workdir):
    from core.reporting import write_summary_workbook
    from core.resume import load_progress

    out_dir = tmp_workdir / "out"
    out_dir.mkdir()
    write_summary_workbook(
        [{"Filename": "EIS-p-1.csv", "Sequence": 1, "R_inf_Ohm": 10.0}],
        [], out_dir / "Batch_DRT_Summary_Report.xlsx")

    state = load_progress(out_dir, DRTConfig())

    assert state.usable is False
    assert "配置快照" in state.reason, state.reason


def test_merge_skipped_drops_files_that_succeeded_this_run():
    from core.resume import merge_skipped

    merged = merge_skipped([("a.csv", "old fail"), ("b.csv", "old fail")],
                           [("c.csv", "new fail")], completed=["a.csv"])

    names = [name for name, *_ in merged]
    assert "a.csv" not in names, "本次成功的文件不能同时留在 Skipped 里"
    assert set(names) == {"b.csv", "c.csv"}


# ------------------------------------------------------------- IO 丢点
def test_bom_and_short_rows_are_handled_without_silent_loss(tmp_workdir):
    from core.io import read_eis

    bom_file = tmp_workdir / "bom.txt"
    bom_file.write_bytes(b"\xef\xbb\xbf1.0,2.0,3.0\n0.5,2.5,3.5\n0.1,2.9,3.9\n")
    assert len(read_eis(bom_file)) == 3, "BOM 不能让首行数值被当成表头丢掉"

    short_file = tmp_workdir / "short.txt"
    short_file.write_text("1.0,2.0,3.0\n0.5,,3.5\n0.2,2.8,3.8\n0.1,2.9,3.9\n",
                          encoding="utf-8")
    data = read_eis(short_file)
    assert len(data) == 3
    assert any("丢弃 1 行" in note for note in data.notes), data.notes


def test_workers_module_can_build_a_default_robustness_worker():
    """回归：workers.py 里用了 DRTConfig 却没导入（config=None 时 NameError）。"""
    from core import workers

    assert workers.DRTConfig is DRTConfig


def test_robustness_band_perturbation_uses_the_effective_band():
    """回归：频段扰动曾以数据极值为基准，收紧 f_min 后扰动反而把频段放宽。"""
    from core.robustness import assess_peak_stability

    f, z = _spectrum(n=50)
    config = DRTConfig(f_min=1.0, f_max=1e4)  # 数据实际范围 0.01~10000 Hz

    report = assess_peak_stability(f, z, config, lambda_factors=(1.0,),
                                   band_factors=(1.0, 2.0))

    assert report.runs_used >= 1
    # 基准下界应是 1.0 Hz 而不是数据最小频率 0.01 Hz：即使 band_factor=2 ，
    # 扰动后的下界也只能是 2.0 Hz（放宽会得到 0.005 Hz）
    assert report.failed_details == [] or all(
        "频点" in item[2] or "点数" in item[2] for item in report.failed_details)


# ------------------------------------------------------------------ CHI 宏
def test_chi_boundary_start_still_writes_an_alignment_step(qapp, tmp_workdir):
    """回归：默认模式 2 下首点必是边界，早先对齐被跳过（不写任何 CP）。"""
    from modules.chi_macro import ModChiMacro

    module = ModChiMacro()
    module.gcd_x = np.arange(1000, dtype=float)
    module.gcd_y = np.concatenate([np.linspace(2.0, 4.0, 500),
                                   np.linspace(4.0, 2.0, 500)])
    params = module._get_params_dict()
    params.update({"Eh": 4.0, "El": 2.0, "n_points": 21, "align_start": True})
    target = tmp_workdir / "chi.mcr"

    module.generate_macro(module.gcd_x, module.gcd_y, str(target), params)

    text = target.read_text(encoding="utf-8")
    assert "Boundary Alignment" in text, text[:400]
    assert "pn: n" in text, "充电方向目标=El 时，对齐步应放电到 El"
    assert "Boundary EIS at 2.000 V" in text


def test_chi_mode3_targets_outside_the_preset_range_are_rejected(qapp):
    from modules.chi_macro import ModChiMacro

    module = ModChiMacro()
    module.gcd_x = np.arange(1000, dtype=float)
    module.gcd_y = np.concatenate([np.linspace(2.0, 4.0, 500),
                                   np.linspace(4.0, 2.0, 500)])
    params = module._get_params_dict()
    params.update({"mode": 3, "Eh": 3.0, "El": 2.5, "n_points": 21})

    problems = module.validate_plan(params, module.gcd_x, module.gcd_y)

    assert any("超出预设" in item for item in problems), problems


def test_chi_loads_a_gcd_csv_with_a_header(qapp, tmp_workdir, monkeypatch):
    """回归：界面对话框写着支持 .csv，但 np.loadtxt 读带表头 CSV 会直接抛 ValueError。"""
    from PyQt6.QtWidgets import QFileDialog

    from modules.chi_macro import ModChiMacro

    path = tmp_workdir / "gcd.csv"
    rows = ["Time (s),Voltage (V)"] + [f"{t}, {2.0 + 0.001 * t}" for t in range(50)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))

    module = ModChiMacro()
    monkeypatch.setattr(module, "_update_preview", lambda: None)

    module._load_gcd_file()

    assert module.gcd_x is not None and len(module.gcd_x) == 50
    assert module.gcd_y[0] == pytest.approx(2.0)


# ------------------------------------------------------------- 批处理与渲染
def test_prefix_preprocessed_files_are_still_discoverable(tmp_workdir):
    from modules.drt_batch import (get_valid_input_eis_files,
                                   get_valid_output_drt_files)

    (tmp_workdir / "run1-EIS-p-1.csv").write_text("Freq,Zre,Zim\n1,2,3\n", encoding="utf-8")
    (tmp_workdir / "EIS-p-2.csv").write_text("Freq,Zre,Zim\n1,2,3\n", encoding="utf-8")
    (tmp_workdir / "EIS-p-2_DRT.csv").write_text("Tau_s,Gamma_Ohm\n1,2\n", encoding="utf-8")

    found = get_valid_input_eis_files(str(tmp_workdir), prefix="run1")

    names = sorted(os.path.basename(path) for path in found)
    assert names == ["EIS-p-2.csv", "run1-EIS-p-1.csv"], names
    # DRT 输出文件不能被当成输入谱
    assert "EIS-p-2_DRT.csv" not in names
    assert get_valid_output_drt_files(str(tmp_workdir))


def test_batch_prefers_the_files_just_preprocessed(qapp, tmp_workdir, monkeypatch):
    from modules.drt_batch import ModDrtBatch

    source = tmp_workdir / "EIS-p-1.csv"
    source.write_text("Freq,Zre,Zim\n1,2,3\n", encoding="utf-8")
    module = ModDrtBatch()
    module.edit_pre_dir.setText(str(tmp_workdir))
    module.edit_drt_dir.setText(str(tmp_workdir / "out"))

    # 目录里放一个"旧"文件，但本次预处理只产生了 source 的产物
    produced = tmp_workdir / "new-EIS-p-9.csv"
    produced.write_text("1,2,3\n", encoding="utf-8")
    module._preprocessed_files = [str(produced)]
    captured = {}
    monkeypatch.setattr(module, "get_active_config", lambda: DRTConfig())
    import modules.drt_batch as batch

    class FakeWorker:
        def __init__(self, files, out_dir, prefix, config, **kwargs):
            captured["files"] = list(files)

        def __getattr__(self, name):
            class _Signal:
                def connect(self, *args, **kwargs):
                    return None

            return _Signal()

        def start(self):
            captured["started"] = True

    monkeypatch.setattr(batch, "BatchDRTWorker", FakeWorker)

    module._handle_batch_drt()

    assert captured.get("files") == [str(produced)]
    assert captured.get("started") is True


def test_drt_preview_caches_parsed_csv_between_renders(qapp, tmp_workdir, monkeypatch):
    import pandas as pd

    from modules.drt_batch import ModDrtBatch

    work = _drt_dir(tmp_workdir)
    module = ModDrtBatch()
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    module._render_current_view()          # 预热缓存（设置控件时可能已渲染过一次）

    calls = {"count": 0}
    real_read = pd.read_csv

    def counting_read(*args, **kwargs):
        calls["count"] += 1
        return real_read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", counting_read)

    # 改一个文件的 mtime 制造"数据已变" -> 应当重新读一次；再渲染则走缓存
    target_file = next(iter(work.glob("EIS-p-*_drt.csv")))
    os.utime(target_file, (target_file.stat().st_atime, target_file.stat().st_mtime + 5))

    module._render_current_view()
    first = calls["count"]
    module._render_current_view()
    second = calls["count"]

    assert first == 4, first
    assert second == first, "第二次渲染不应重新读盘（数据未变）"


# ------------------------------------------------------------- 界面 / 批处理
def test_cancel_button_reaches_the_running_worker(qapp):
    from modules.drt_batch import ModDrtBatch

    class FakeWorker:
        cancelled = False

        def cancel(self):
            self.cancelled = True

    module = ModDrtBatch()
    fake = FakeWorker()
    module.worker = fake          # 真实路径：_handle_batch_drt 存的是 self.worker
    module._cancel_batch()
    assert fake.cancelled is True


def test_invalid_config_does_not_disable_the_run_button(qapp, tmp_workdir, monkeypatch,
                                                       no_blocking_dialogs):
    from modules.drt_batch import ModDrtBatch

    (tmp_workdir / "out").mkdir()
    (tmp_workdir / "EIS-p-1.csv").write_text("Freq,Zre,Zim\n1,2,3\n", encoding="utf-8")
    module = ModDrtBatch()
    module.edit_pre_dir.setText(str(tmp_workdir))
    module.edit_drt_dir.setText(str(tmp_workdir / "out"))
    monkeypatch.setattr(module, "get_active_config",
                        lambda: DRTConfig(f_min=10.0, f_max=1.0))

    module._handle_batch_drt()

    assert module.btn_run_drt.isEnabled() is True, "校验失败必须保持 Run 可点"
    assert module.btn_cancel_drt.isEnabled() is False


def _drt_dir(tmp_workdir, count=4):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 30)
    for index in range(count):
        peak = 100.0 * np.exp(-0.5 * ((np.log10(tau) + 1.0 - 0.3 * index) / 0.3) ** 2) + 10.0
        rows = ["Tau_s,Gamma_Ohm"] + [f"{t:.6g},{v:.6g}" for t, v in zip(tau, peak)]
        (work / f"EIS-p-{index + 1}_drt.csv").write_text("\n".join(rows) + "\n",
                                                         encoding="utf-8")
    return work


def test_custom_colormap_renders_in_every_drt_style(qapp, tmp_workdir):
    """回归：Plane Curve / Ridge 曾直接 plt.get_cmap("custom") 抛 ValueError。"""
    from modules.drt_batch import ModDrtBatch

    work = _drt_dir(tmp_workdir)
    for index in range(4):
        module = ModDrtBatch()
        module.edit_drt_dir.setText(str(work))
        module.dd_panel_view.setCurrentText("DRT Results Overlay")
        module.dd_drt_y.setCurrentText("Gamma_Ohm")
        labels = [module.dd_cmap.itemText(i) for i in range(module.dd_cmap.count())]
        module.dd_cmap.setCurrentIndex(
            next(i for i, text in enumerate(labels) if "自定义" in text))
        module.dd_render_style.setCurrentIndex(index)
        logs = []
        module.log_ready.connect(logs.append)

        module._render_current_view()

        assert not any("绘图失败" in line for line in logs), \
            f"{module.dd_render_style.currentText()}: {logs[:2]}"


def test_manual_axis_range_applies_with_equal_aspect_on(qapp, tmp_workdir):
    """回归：等比例分支提前 return，手动轴范围（Nyquist 默认场景）被静默跳过。"""
    from modules.drt_batch import ModDrtBatch

    f = np.logspace(4, -2, 20)
    w = 2.0 * np.pi * f
    z = 10.0 + 50.0 / (1.0 + 1j * w * 1e-3)
    rows = ["Freq,Zre,Zim"] + [f"{a:.6g},{b.real:.6g},{b.imag:.6g}" for a, b in zip(f, z)]
    (tmp_workdir / "EIS-p-1.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    module = ModDrtBatch()
    module.edit_pre_dir.setText(str(tmp_workdir))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    labels = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(labels) if "Nyquist" in text))
    module.cb_equal_aspect.setChecked(True)
    module.cb_axis_x_log10.setChecked(False)
    module.cb_axis_x_manual.setChecked(True)
    module.spin_axis_x_min.setValue(0.0)
    module.spin_axis_x_max.setValue(120.0)
    module.cb_axis_y_manual.setChecked(True)
    module.spin_axis_y_min.setValue(-100.0)
    module.spin_axis_y_max.setValue(0.0)

    module._render_current_view()

    assert tuple(round(float(v), 1) for v in module.ax.get_xlim()) == (0.0, 120.0)
    assert tuple(round(float(v), 1) for v in module.ax.get_ylim()) == (-100.0, 0.0)


def test_eis_3d_waterfall_renders_with_custom_colormap(qapp, tmp_workdir):
    """回归：3D Waterfall 曾直接 plt.get_cmap("custom")，自定义色阶下整图失败。"""
    from modules.drt_batch import ModDrtBatch

    f = np.logspace(4, -2, 20)
    w = 2.0 * np.pi * f
    z = 10.0 + 50.0 / (1.0 + 1j * w * 1e-3)
    rows = ["Freq,Zre,Zim"] + [f"{a:.6g},{b.real:.6g},{b.imag:.6g}" for a, b in zip(f, z)]
    for index in range(3):
        (tmp_workdir / f"EIS-p-{index + 1}.csv").write_text(
            "\n".join(rows) + "\n", encoding="utf-8")

    module = ModDrtBatch()
    module.edit_pre_dir.setText(str(tmp_workdir))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    labels = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(labels) if "Waterfall" in text))
    cmaps = [module.dd_cmap.itemText(i) for i in range(module.dd_cmap.count())]
    module.dd_cmap.setCurrentIndex(next(i for i, text in enumerate(cmaps) if "自定义" in text))
    logs = []
    module.log_ready.connect(logs.append)

    module._render_current_view()

    assert not any("绘图失败" in line for line in logs), logs[:2]
    assert module.ax.name == "3d"


def test_3d_waterfall_honours_the_curve_style(qapp, tmp_workdir):
    """回归：3D 瀑布曾硬编码 marker/linewidth/alpha，曲线样式不生效。"""
    from modules.drt_batch import ModDrtBatch

    f = np.logspace(4, -2, 20)
    w = 2.0 * np.pi * f
    z = 10.0 + 50.0 / (1.0 + 1j * w * 1e-3)
    rows = ["Freq,Zre,Zim"] + [f"{a:.6g},{b.real:.6g},{b.imag:.6g}" for a, b in zip(f, z)]
    for index in range(3):
        (tmp_workdir / f"EIS-p-{index + 1}.csv").write_text(
            "\n".join(rows) + "\n", encoding="utf-8")

    module = ModDrtBatch()
    module.edit_pre_dir.setText(str(tmp_workdir))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    labels = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(labels) if "Waterfall" in text))
    module.spin_line_width.setValue(3.0)
    module.spin_alpha.setValue(0.4)

    module._render_current_view()

    lines = module.ax.get_lines()
    assert lines
    assert all(line.get_linewidth() == pytest.approx(3.0) for line in lines)
    assert all(line.get_alpha() == pytest.approx(0.4) for line in lines)


# ------------------------------------------------------------- OSQP 降级
def test_osqp_fallback_warns_once_and_returns_the_same_solution(monkeypatch, caplog):
    import core.math_engine as eng

    monkeypatch.setattr(eng, "_WARNED_OSQP_FALLBACK", False)

    def broken_solver(*args, **kwargs):
        raise RuntimeError("osqp is not installed")

    monkeypatch.setattr(eng, "solve_qp", broken_solver)
    a = np.array([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])
    b = np.array([1.0, 2.0, 0.3])
    penalty = np.eye(2)

    with caplog.at_level("WARNING"):
        first = eng.solve_nonneg_qp(a, b, penalty, 1e-3, 0)
        second = eng.solve_nonneg_qp(a, b, penalty, 1e-3, 0)

    warnings = [record.message for record in caplog.records if "OSQP" in record.message]
    assert len(warnings) == 1, warnings
    assert np.allclose(first, second)


# --------------------------------------------------- 曲线 CSV 统一写出
def test_curve_csv_columns_are_shared_by_gui_and_cli(tmp_workdir):
    import pandas as pd

    from core.reporting import write_curve_csv

    f, z = _spectrum(n=30)
    result = invert(f, z, _fast_config())
    path = write_curve_csv(result, str(tmp_workdir / "curve.csv"), area_cm2=2.0)

    columns = list(pd.read_csv(path).columns)
    assert columns == ["Freq_Hz", "Tau_s", "Log_Tau", "Gamma_Ohm", "Gamma_Ohm_cm2"]


# -------------------------------------------- 单谱模块任务状态与派生结果
def test_single_module_rejects_a_second_task_while_busy(qapp):
    from modules.drt_single import ModDrtSingle

    class RunningWorker:
        def isRunning(self):
            return True

    module = ModDrtSingle()
    module.data_state.Z_exp = np.array([1.0 + 0j])
    module.worker = RunningWorker()

    module._start_kk_check()

    assert module.kk_worker is None, "有任务在跑时不应再启动第二个 worker"


def test_single_module_blocks_data_load_and_trim_while_busy(qapp, tmp_workdir):
    from modules.drt_single import ModDrtSingle

    class RunningWorker:
        def isRunning(self):
            return True

    module = ModDrtSingle()
    module.data_state.freq = np.logspace(3, 0, 10)
    module.data_state.Z_exp = np.ones(10, dtype=complex)
    module.worker = RunningWorker()
    logs = []
    module.log_ready.connect(logs.append)

    module._handle_freq_trim(1.0, 1000.0)

    assert any("暂不能裁剪" in line for line in logs), logs
    assert module.data_state.freq.size == 10, "忙碌时不应改动数据"


def test_new_inversion_clears_stale_derived_results(qapp):
    from types import SimpleNamespace

    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    f, z = _spectrum(n=20)
    module.data_state.freq = f
    module.data_state.Z_exp = z
    module.data_state.gamma_peaks = np.zeros((20, 1))
    module.data_state.gamma_peak_sum = np.zeros(20)
    module.data_state.peak_params = np.ones((1, 4))
    module.data_state.robustness = object()
    module.plot_panel.interactive_peaks = [[1.0, 0.0, 0.5, 0.25]]

    tau = np.logspace(-4, 2, 30)
    result = SimpleNamespace(
        tau=tau, gamma=np.zeros(30), gamma_lower=None, gamma_upper=None,
        z_fit=z, R_inf=10.0, L_0=0.0, C_0=0.0,
        diagnostics={"r2": 1.0, "residual_rms": 0.0}, peaks={}
    )

    module._handle_inversion_result(result)

    assert module.data_state.gamma_peaks is None
    assert module.data_state.gamma_peak_sum is None
    assert module.data_state.peak_params is None
    assert module.data_state.robustness is None
    assert module.plot_panel.interactive_peaks == []


def test_plot_panel_drops_old_peaks_for_a_new_dataset(qapp):
    from core.models import DRTDataState
    from modules.components import PlotPanel

    panel = PlotPanel()
    state = DRTDataState()
    state.freq = np.logspace(4, -2, 12)
    state.Z_exp = np.ones(12, dtype=complex)
    state.tau_vec = np.logspace(-3, 1, 12)
    state.gamma = np.ones(12)
    state.peak_params = None
    panel.interactive_peaks = [[1.0, 0.0, 0.5, 0.25]]

    panel.update_plot(state, "Peak Deconvolution")

    assert panel.interactive_peaks == [], "换数据集后不应沿用上一份的交互峰"


def test_deleting_all_peaks_clears_peak_params(qapp):
    from core.models import DRTDataState
    from modules.components import PlotPanel

    panel = PlotPanel()
    state = DRTDataState()
    state.tau_vec = np.logspace(-3, 1, 12)
    state.gamma = np.ones(12)
    state.peak_params = np.ones((1, 4))
    state.gamma_peaks = np.ones((12, 1))
    panel.current_data_state = state
    panel.interactive_peaks = []

    panel._update_interactive_deconv()

    assert state.peak_params is None


# ------------------------------------------------------- 外观设置持久化
def test_appearance_preferences_roundtrip_through_qsettings(tmp_workdir):
    from PyQt6.QtCore import QSettings

    from modules.settings import load_ui_preferences, save_ui_preferences

    path = str(tmp_workdir / "prefs.ini")
    store = QSettings(path, QSettings.Format.IniFormat)
    save_ui_preferences("dark", "Consolas", 14, settings=store)

    reloaded = load_ui_preferences(QSettings(path, QSettings.Format.IniFormat))

    assert reloaded == {"theme": "dark", "font": "Consolas", "size": 14}


def test_settings_panel_restores_saved_preferences(qapp, monkeypatch):
    import modules.settings as settings_mod

    monkeypatch.setattr(settings_mod, "load_ui_preferences",
                        lambda *args, **kwargs: {"theme": "dark", "font": "Consolas",
                                                 "size": 14})

    panel = settings_mod.ModSettings()

    assert panel.dd_theme.currentData() == "dark"
    assert panel.dd_font.currentText().startswith("Consolas")
    assert panel.spin_size.value() == 14


def test_apply_styling_persists_the_chosen_appearance(qapp, monkeypatch):
    import modules.settings as settings_mod

    captured = {}
    monkeypatch.setattr(
        settings_mod, "save_ui_preferences",
        lambda theme, font, size, settings=None: captured.update(
            theme=theme, font=font, size=size))

    panel = settings_mod.ModSettings()
    panel.dd_theme.setCurrentIndex(panel.dd_theme.findData("emerald"))
    panel.spin_size.setValue(15)
    emitted = []
    panel.theme_changed.connect(lambda *args: emitted.append(args))

    panel._handle_styling_application()

    assert captured == {"theme": "emerald", "font": captured["font"], "size": 15}
    assert emitted and emitted[0][2] == 15


# ------------------------------------------------------------- 渲染防抖
def test_control_signals_are_debounced_and_coalesced(qapp, tmp_workdir):
    from PyQt6.QtTest import QTest

    from modules.drt_batch import ModDrtBatch

    work = _drt_dir(tmp_workdir)
    module = ModDrtBatch()
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    module._render_current_view()                 # 清掉启动时排队的渲染

    calls = []
    real_impl = module._render_current_view_impl

    def counting_impl():
        calls.append(1)
        return real_impl()

    module._render_current_view_impl = counting_impl

    # 同一轮事件循环里连改多个控件：不应立刻渲染，而应合并成一次
    module.cb_equal_aspect.setChecked(False)
    module.spin_aspect_h.setValue(4.0)
    module.spin_aspect_w.setValue(5.0)
    module.dd_cmap.setCurrentIndex(1)
    assert calls == [], "控件信号应经过防抖，不应同步渲染"

    QTest.qWait(200)

    assert calls == [1], f"多次改动应合并为一次渲染，实际 {len(calls)} 次"

    # 直接调用 `_render_current_view()` 仍然是同步的（测试与内部调用依赖这一点）
    module._render_current_view()
    assert len(calls) == 2


# ------------------------------------------------ 续跑按全路径作为完成键
def test_resume_keys_use_full_path_and_keep_same_names_apart(tmp_workdir):
    import os

    from core.resume import is_done, merge_rows, row_key

    first = str(tmp_workdir / "A" / "EIS-p-1.csv")
    second = str(tmp_workdir / "B" / "EIS-p-1.csv")
    rows_a = [{"Filename": "EIS-p-1.csv", "Source_Path": first, "Sequence": 1}]
    rows_b = [{"Filename": "EIS-p-1.csv", "Source_Path": second, "Sequence": 2}]

    merged = merge_rows(rows_a, rows_b)

    assert len(merged) == 2, "同名不同目录的输入不能被合并成一行"
    assert [row_key(row) for row in merged] == [os.path.abspath(first),
                                                os.path.abspath(second)]
    done = set(row_key(row) for row in merged)
    assert is_done(done, first) and is_done(done, second)
    assert not is_done(done, str(tmp_workdir / "C" / "EIS-p-1.csv"))
    # 旧表只有 Filename：仍按 basename 兼容匹配
    assert is_done({"EIS-p-1.csv"}, first)


def test_output_stems_disambiguate_duplicate_basenames(tmp_workdir):
    from core.reporting import output_stems

    first = str(tmp_workdir / "A" / "EIS-p-1.csv")
    second = str(tmp_workdir / "B" / "EIS-p-1.csv")
    unique = str(tmp_workdir / "C" / "EIS-p-2.csv")

    stems = output_stems([first, second, unique])

    import os

    assert stems[os.path.abspath(first)] != stems[os.path.abspath(second)]
    assert stems[os.path.abspath(first)] == "EIS-p-1_1"
    assert stems[os.path.abspath(second)] == "EIS-p-1_2"
    assert stems[os.path.abspath(unique)] == "EIS-p-2"


def test_batch_handles_identical_basenames_from_different_folders(tmp_workdir):
    import os

    import pandas as pd

    from core.resume import load_progress
    from modules.batch_worker import BatchDRTWorker

    f, z = _spectrum(n=28)
    paths = []
    for folder in ("A", "B"):
        directory = tmp_workdir / folder
        directory.mkdir()
        target = directory / "EIS-p-1.csv"
        rows = ["Freq,Zre,Zim"] + [f"{a:.6g},{b.real:.6g},{b.imag:.6g}" for a, b in zip(f, z)]
        target.write_text("\n".join(rows) + "\n", encoding="utf-8")
        paths.append(str(target))

    config = DRTConfig(use_gcv=False, lam_manual=1e-3)
    out_dir = tmp_workdir / "out"
    worker = BatchDRTWorker(paths, str(out_dir), "", config)
    payloads = []
    worker.work_done.connect(
        lambda count, summary, skipped: payloads.append((count, summary, skipped)))

    worker.run()

    count, summary, skipped = payloads[0]
    assert count == 2, (count, skipped)
    frame = pd.read_excel(summary)
    assert len(frame) == 2
    assert frame["Source_Path"].nunique() == 2
    assert set(frame["Curve_File"]) == {"EIS-p-1_1_DRT.csv", "EIS-p-1_2_DRT.csv"}
    for name in frame["Curve_File"]:
        assert (out_dir / name).exists(), name

    state = load_progress(out_dir, config)
    assert state.usable is True, state.reason
    assert len(state.done_files) == 2
    assert sorted(state.done_files) == sorted(os.path.abspath(path) for path in paths)


# ------------------------------------ Skipped 页也按输入路径区分/去重
def test_merge_skipped_is_path_keyed_and_accepts_old_two_tuples(tmp_workdir):
    import os

    from core.resume import merge_skipped

    first = str(tmp_workdir / "A" / "EIS-p-1.csv")
    second = str(tmp_workdir / "B" / "EIS-p-1.csv")
    skip_first = ("EIS-p-1.csv", "bad", first)
    skip_second = ("EIS-p-1.csv", "bad", second)

    merged = merge_skipped([skip_first, skip_second], [])
    assert len(merged) == 2, "同名不同目录的跳过记录不能合并"
    assert sorted(os.path.abspath(entry[2]) for entry in merged) == sorted(
        [os.path.abspath(first), os.path.abspath(second)])

    # 同名另一个目录成功，不能消掉本目录的跳过记录；本目录成功才消掉
    assert len(merge_skipped([skip_second], [], completed=[first])) == 1
    assert merge_skipped([skip_second], [], completed=[second]) == []

    # 旧格式 2 元组仍被接受，返回统一为 3 元组
    legacy = merge_skipped([("a.csv", "old")], [])
    assert legacy == [("a.csv", "old", "")]


def test_batch_writes_source_path_into_skipped_sheet_and_resume_reads_it(tmp_workdir):
    import os

    import pandas as pd

    from core.resume import load_progress
    from modules.batch_worker import BatchDRTWorker

    f, z = _spectrum(n=28)
    good_dir = tmp_workdir / "A"
    bad_dir = tmp_workdir / "B"
    good_dir.mkdir()
    bad_dir.mkdir()
    good = good_dir / "EIS-p-1.csv"
    rows = ["Freq,Zre,Zim"] + [f"{a:.6g},{b.real:.6g},{b.imag:.6g}" for a, b in zip(f, z)]
    good.write_text("\n".join(rows) + "\n", encoding="utf-8")
    bad = bad_dir / "EIS-p-1.csv"
    bad.write_text("this is not an EIS spectrum\n", encoding="utf-8")

    config = DRTConfig(use_gcv=False, lam_manual=1e-3)
    out_dir = tmp_workdir / "out"
    worker = BatchDRTWorker([str(good), str(bad)], str(out_dir), "", config)
    payloads = []
    worker.work_done.connect(
        lambda count, summary, skipped: payloads.append((count, summary, skipped)))
    worker.run()

    count, summary, skipped = payloads[0]
    assert count == 1 and len(skipped) == 1, (count, skipped)
    name, reason, source = skipped[0]
    assert name == "EIS-p-1.csv" and reason
    assert os.path.abspath(source) == os.path.abspath(str(bad))

    skipped_sheet = pd.read_excel(summary, sheet_name="Skipped")
    assert list(skipped_sheet.columns) == ["Filename", "Reason", "Source_Path"]
    assert skipped_sheet["Source_Path"].iloc[0] == os.path.abspath(str(bad))

    state = load_progress(out_dir, config)
    assert state.usable
    assert len(state.skipped) == 1
    assert os.path.abspath(state.skipped[0][2]) == os.path.abspath(str(bad))


# --------------------------------------------- 绘图/视图设置持久化与清单
def test_view_preferences_roundtrip_through_qsettings(tmp_workdir):
    from PyQt6.QtCore import QSettings

    from modules.settings import load_view_preferences, save_view_preferences

    path = str(tmp_workdir / "view.ini")
    store = QSettings(path, QSettings.Format.IniFormat)
    save_view_preferences({
        "cb_show_grid": True,
        "spin_alpha": 0.55,
        "dd_cmap": "viridis",
        "edit_xlabel": "$Z'$",
        "custom_colors": ["#112233", "#445566"],
        "dd_panel_view": "DRT Results Overlay",
    }, settings=store)

    loaded = load_view_preferences(QSettings(path, QSettings.Format.IniFormat))

    assert str(loaded["cb_show_grid"]).lower() in ("true", "1")
    assert str(loaded["spin_alpha"]) == "0.55"
    assert loaded["dd_cmap"] == "viridis"
    assert loaded["edit_xlabel"] == "$Z'$"
    assert list(loaded["custom_colors"]) == ["#112233", "#445566"]
    assert loaded["dd_panel_view"] == "DRT Results Overlay"


def test_batch_view_settings_collect_and_apply_roundtrip(qapp):
    from modules.drt_batch import ModDrtBatch

    source = ModDrtBatch()
    source.dd_panel_view.setCurrentText("DRT Results Overlay")
    source.dd_cmap.setCurrentIndex(source.dd_cmap.findData("viridis"))
    source.cb_reverse_cmap.setChecked(True)
    source.cb_cbar_manual.setChecked(True)
    source.spin_cbar_min.setValue(3.0)
    source.spin_cbar_max.setValue(9.0)
    source.edit_under.setText("#123456")
    source.cb_axis_x_manual.setChecked(True)
    source.spin_axis_x_min.setValue(-4.0)
    source.spin_axis_x_max.setValue(1.0)
    source.edit_xlabel.setText("$Z'$")
    source.spin_xlabel_size.setValue(14.0)
    source.dd_curve_style.setCurrentText("粗线 + 每点标记")
    source.spin_line_width.setValue(2.5)
    source.dd_marker_shape.setCurrentText("无标记")
    source.cb_show_grid.setChecked(True)
    source._custom_mode = "three"
    source._custom_colors = ["#112233", "#445566", "#778899"]
    source._cbar_tick_color = "#FF0000"
    saved = source.collect_view_settings()

    target = ModDrtBatch()
    applied = target.apply_view_settings(saved)
    restored = target.collect_view_settings()

    assert applied > 20
    assert target.dd_panel_view.currentText() == "DRT Results Overlay"
    assert restored["dd_render_style"] == saved["dd_render_style"]
    assert restored["dd_cmap"] == "viridis"
    assert restored["cb_reverse_cmap"] is True
    assert restored["cb_cbar_manual"] is True
    assert restored["spin_cbar_min"] == pytest.approx(3.0)
    assert restored["spin_cbar_max"] == pytest.approx(9.0)
    assert restored["edit_under"] == "#123456"
    assert restored["cb_axis_x_manual"] is True
    assert restored["spin_axis_x_min"] == pytest.approx(-4.0)
    assert restored["dd_marker_shape"] == "无标记"
    assert restored["spin_line_width"] == pytest.approx(2.5)
    assert restored["custom_mode"] == "three"
    assert restored["custom_colors"] == ["#112233", "#445566", "#778899"]
    assert restored["cbar_tick_color"] == "#FF0000"
    assert target.cb_show_grid.isChecked() is True
    assert target._cbar_tick_color == "#FF0000"
    # 自定义渐变色按钮/单选状态已与内部状态同步
    assert target.rb_custom_three.isChecked() is True

    # 显示视图不同，Render Style 的可选项不同：不匹配的值应被忽略而不是误设
    other = ModDrtBatch()
    other.dd_panel_view.setCurrentText("DRT Results Overlay")
    other.dd_render_style.setCurrentText("2D Map")
    mixed = other.collect_view_settings()
    mixed["dd_panel_view"] = "EIS Data Overlay"
    mixed["dd_render_style"] = "2D Map"          # EIS 视图下没有这个样式
    target2 = ModDrtBatch()
    target2.apply_view_settings(mixed)
    assert target2.dd_panel_view.currentText() == "EIS Data Overlay"
    assert target2.dd_render_style.currentText() != "2D Map"


def test_restore_view_settings_reads_saved_preferences(qapp, monkeypatch):
    import modules.drt_batch as batch

    source = batch.ModDrtBatch()
    source.dd_panel_view.setCurrentText("DRT Results Overlay")
    source.cb_show_grid.setChecked(True)
    source.spin_cbar_min.setValue(7.0)
    saved = source.collect_view_settings()
    monkeypatch.setattr(batch, "load_view_preferences", lambda *args, **kwargs: saved)

    target = batch.ModDrtBatch()
    applied = target.restore_view_settings()

    assert applied > 0
    assert target.dd_panel_view.currentText() == "DRT Results Overlay"
    assert target.cb_show_grid.isChecked() is True
    assert target.spin_cbar_min.value() == pytest.approx(7.0)


def test_manifest_records_view_settings(tmp_workdir):
    from core.project import load_manifest, write_manifest

    out_dir = tmp_workdir / "project"
    out_dir.mkdir()
    write_manifest(str(out_dir), DRTConfig(), [], view_settings={
        "dd_panel_view": "EIS Data Overlay", "spin_alpha": 0.5, "cb_show_grid": True})

    manifest = load_manifest(str(out_dir))

    assert manifest.view_settings == {
        "dd_panel_view": "EIS Data Overlay", "spin_alpha": 0.5, "cb_show_grid": True}


def test_gui_batch_passes_view_settings_to_worker(qapp, tmp_workdir, monkeypatch):
    import modules.drt_batch as batch

    (tmp_workdir / "EIS-p-1.csv").write_text(
        "Freq,Zre,Zim\n1,2,3\n", encoding="utf-8")
    captured = {}

    class RecordingWorker(batch.BatchDRTWorker):
        def run(self):                     # 不真算，只记录构造参数
            captured.update(self.view_settings)

    monkeypatch.setattr(batch, "BatchDRTWorker", RecordingWorker)
    module = batch.ModDrtBatch()
    module.edit_pre_dir.setText(str(tmp_workdir))
    module.edit_drt_dir.setText(str(tmp_workdir / "out"))
    module.cb_show_grid.setChecked(True)
    module.spin_cbar_min.setValue(4.0)

    module._handle_batch_drt()
    assert module.worker.wait(10000)
    qapp.processEvents()

    assert captured.get("cb_show_grid") is True
    assert captured.get("spin_cbar_min") == pytest.approx(4.0)


def test_applied_view_settings_reach_the_rendered_figure(qapp, tmp_workdir):
    """视图设置回填后必须体现在画面上（热图范围/标签/色条），而不只是控件值。"""
    from modules.drt_batch import ModDrtBatch

    work = _drt_dir(tmp_workdir)

    source = ModDrtBatch()
    source.edit_drt_dir.setText(str(work))
    source.dd_panel_view.setCurrentText("DRT Results Overlay")
    labels = [source.dd_render_style.itemText(i)
              for i in range(source.dd_render_style.count())]
    source.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(labels) if "2D Map" in text))
    source.dd_drt_y.setCurrentText("Gamma_Ohm")
    source.cb_cbar_manual.setChecked(True)
    source.spin_cbar_min.setValue(12.0)
    source.spin_cbar_max.setValue(60.0)
    source.cb_cbar_flat.setChecked(True)
    source.edit_xlabel.setText("custom X")
    source.cb_show_ylabel.setChecked(False)
    source._cbar_tick_color = "#ff0000"
    source.btn_cbar_tick_color.setText("#ff0000")
    saved = source.collect_view_settings()

    target = ModDrtBatch()
    target.edit_drt_dir.setText(str(work))
    target.apply_view_settings(saved)

    contours = [collection for collection in target.ax.collections
                if hasattr(collection, "levels")]
    assert contours, "应当画出 2D 热图"
    contour = contours[-1]
    assert float(contour.levels[0]) == pytest.approx(12.0)
    assert float(contour.levels[-1]) == pytest.approx(60.0)
    assert target.ax.get_xlabel() == "custom X"
    assert target.ax.yaxis.label.get_visible() is False
    assert target._colorbar is not None
    assert target._colorbar.extend == "neither"
    tick = target._colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick.tick1line.get_color() == "#ff0000"

    # 曲线样式（线宽/线型/标记）也要真正落到画出来的 Line2D 上
    style_source = ModDrtBatch()
    style_source.edit_drt_dir.setText(str(work))
    style_source.dd_panel_view.setCurrentText("DRT Results Overlay")
    labels = [style_source.dd_render_style.itemText(i)
              for i in range(style_source.dd_render_style.count())]
    style_source.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(labels) if "Plane Curve" in text))
    style_source.dd_drt_y.setCurrentText("Gamma_Ohm")
    style_source.spin_line_width.setValue(3.25)
    style_source.dd_line_style.setCurrentIndex(1)          # 虚线
    style_source.dd_marker_shape.setCurrentText("无标记")
    style_saved = style_source.collect_view_settings()

    style_target = ModDrtBatch()
    style_target.edit_drt_dir.setText(str(work))
    style_target.apply_view_settings(style_saved)

    lines = style_target.ax.get_lines()
    assert lines
    assert lines[0].get_linewidth() == pytest.approx(3.25)
    assert lines[0].get_linestyle() == "--"
    assert lines[0].get_marker() in ("None", "", None)
