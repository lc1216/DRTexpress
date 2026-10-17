"""T4.8 并行批处理 与 T4.9 矢量图导出。

T4.8：`drtcli invert --jobs N` 必须是**纯性能开关**——结果与串行逐值一致。
并发实现优先用进程池；受限环境（如本沙箱禁止命名管道）会自动退回线程池，
退回时结果同样必须一致，且要如实告知用户。

T4.9：单谱模块新增矢量图导出（SVG/PDF/PNG），投稿与报告需要矢量图。
"""

import os

import numpy as np
import pandas as pd
import pytest

import drtcli
from core.config import DRTConfig


def _write_spectrum(path, r_ct=150.0, n=45):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / r_ct + 1j * w * 1e-4)
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    return path


def _template(tmp_workdir):
    config = DRTConfig(peak_deconv_enabled=True, peak_tau_positions=(1e-3, 1e-2))
    path = tmp_workdir / "Template_Parameters.txt"
    config.to_file(path)
    return path, config


# ---------------------------------------------------------------- T4.8 并行
@pytest.mark.slow
def test_jobs_flag_produces_identical_results_to_serial(tmp_workdir, capsys):
    template, _ = _template(tmp_workdir)
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv", r_ct=120.0 + 40 * i) for i in (1, 2, 3)]

    serial_dir = tmp_workdir / "serial"
    parallel_dir = tmp_workdir / "parallel"
    base = ["invert", "--config", str(template), "--input", *[str(p) for p in files]]

    assert drtcli.main(base + ["--output", str(serial_dir), "--quiet"]) == drtcli.EXIT_OK
    assert drtcli.main(base + ["--output", str(parallel_dir), "--quiet", "--jobs", "3"]) == drtcli.EXIT_OK
    capsys.readouterr()

    serial = pd.read_excel(serial_dir / "Batch_DRT_Summary_Report.xlsx")
    parallel = pd.read_excel(parallel_dir / "Batch_DRT_Summary_Report.xlsx")

    assert list(serial["Filename"]) == list(parallel["Filename"])
    for column in serial.columns:
        for left, right in zip(serial[column], parallel[column]):
            if isinstance(left, float):
                if np.isnan(left):
                    assert np.isnan(right), column
                else:
                    assert left == right, f"{column}: {left} != {right}"
            else:
                assert left == right, column

    # 每个谱的 DRT 曲线文件也必须一致
    for name in ("EIS-p-1_DRT.csv", "EIS-p-2_DRT.csv", "EIS-p-3_DRT.csv"):
        left = pd.read_csv(serial_dir / name)
        right = pd.read_csv(parallel_dir / name)
        pd.testing.assert_frame_equal(left, right, check_exact=True)


def test_parallel_run_writes_session_files(tmp_workdir, capsys):
    template, _ = _template(tmp_workdir)
    source = _write_spectrum(tmp_workdir / "EIS-p-1.csv")
    out_dir = tmp_workdir / "out"

    assert drtcli.main(["invert", "--config", str(template), "--input", str(source),
                        "--output", str(out_dir), "--jobs", "2", "--quiet"]) == drtcli.EXIT_OK
    capsys.readouterr()

    assert (out_dir / "Session_Info.txt").exists()
    assert DRTConfig.from_file(out_dir / "Session_Parameters.txt") is not None


def test_jobs_is_documented_in_the_help(capsys):
    with pytest.raises(SystemExit):
        drtcli.main(["invert", "--help"])
    out = capsys.readouterr().out
    assert "--jobs" in out
    assert "线程池" in out or "thread" in out.lower()


# ------------------------------------------------------------ T4.9 矢量图导出
def test_figure_export_button_exists_and_is_wired(qapp):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    panel = module.ctrl_panel

    assert hasattr(panel, "btn_export_figure")
    assert hasattr(panel, "export_figure_requested")
    assert not panel.btn_export_figure.isEnabled(), "没有数据时不应可点"


def test_export_current_figure_writes_a_real_svg(qapp, tmp_workdir, monkeypatch):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    # 造一条最简谱并画出来，避免依赖完整反演流程
    freq = np.logspace(4, 0, 20)
    module.data_state.freq = freq
    module.data_state.Z_exp = 10.0 + 1.0 / (1.0 + 1j * freq / 100.0)
    module.current_filename = "EIS-p-1"
    module._refresh_plot()

    target = tmp_workdir / "figure.svg"
    monkeypatch.setattr(
        "modules.drt_single.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(target), "Vector SVG (*.svg)")),
    )

    module._export_current_figure()

    assert target.exists() and target.stat().st_size > 0
    head = target.read_text(encoding="utf-8", errors="ignore")[:400]
    assert "<?xml" in head and "svg" in head.lower(), head


def test_export_current_figure_is_cancellable(qapp, tmp_workdir, monkeypatch):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    monkeypatch.setattr(
        "modules.drt_single.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: ("", "")),
    )
    module._export_current_figure()  # 取消不应抛异常
    assert not list(tmp_workdir.iterdir()), "取消后不应产生文件"


# ------------------------------------------- 界面选项必须来自配置的单一来源
@pytest.mark.parametrize("mode", ["Standard DRT", "Bayesian DRT"])
def test_ci_dropdown_matches_the_config_option_list(qapp, mode):
    """防止再出现"配置接受、引擎实现、界面选不到"的缺口（冒烟时真实踩到）。"""
    from core.config import available_ci_methods
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    panel = module.ctrl_panel
    panel.dd_mode.setCurrentText(mode)

    shown = [panel.dd_ci.itemText(i) for i in range(panel.dd_ci.count())]
    assert shown == list(available_ci_methods(mode)), (mode, shown)


def test_peak_dropdowns_match_the_config_enums(qapp):
    from core.config import _PEAK_MODELS, _PEAK_N_SELECTION
    from modules.drt_single import ModDrtSingle

    # 必须绑定到变量：临时对象会被立刻回收，其控件随之被 Qt 销毁
    module = ModDrtSingle()
    panel = module.ctrl_panel
    shown_models = [panel.dd_peak_model.itemText(i) for i in range(panel.dd_peak_model.count())]
    shown_counts = [panel.dd_peak_count.itemText(i) for i in range(panel.dd_peak_count.count())]
    assert shown_models == list(_PEAK_MODELS)
    assert shown_counts == list(_PEAK_N_SELECTION)
