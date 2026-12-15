"""T4.3：无头命令行入口（drtcli）与汇总表共享构造。

两条要求：
1. `drtcli invert` 能在没有 Qt 的环境里跑完整批处理，输出与 GUI 相同的 CSV 与汇总表；
2. CLI 与 GUI 的汇总行必须逐列一致——共用 `core.reporting.summary_row`，并有测试钉死。
"""

import os

import numpy as np
import pandas as pd
import pytest

import drtcli
from core.config import DRTConfig
from core.reporting import parse_stage_key, quality_flags, summary_row
from core.resume import load_progress
from modules.drt_batch import BatchDRTWorker


def _write_spectrum(path, r_ct=150.0, n=45, fmt="%.8e"):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / r_ct + 1j * w * 1e-4)
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt=fmt)
    return path


def _template(tmp_workdir, **overrides):
    config = DRTConfig(peak_deconv_enabled=True, peak_tau_positions=(1e-3, 1e-2), **overrides)
    path = tmp_workdir / "Template_Parameters.txt"
    config.to_file(path)
    return path, config


def test_parse_stage_key_recognises_charge_and_discharge():
    assert parse_stage_key("EIS-p-3.csv") == (0, 3)
    assert parse_stage_key("EIS-n-12.csv") == (1, 12)
    assert parse_stage_key("eis_p_7.txt") == (0, 7)
    assert parse_stage_key("sample_5.csv") == (2, 5)
    assert parse_stage_key("no_number.csv") == (2, None)


def test_quality_flags_are_empty_for_a_good_row():
    assert quality_flags({"R2": 0.9999, "Residual_RMS_Ohm": 0.4, "R_inf_Ohm": 10.0, "R_Peak_1": 260.0}) == []


def test_quality_flags_catch_low_r2_large_residual_and_dropped_points():
    flags = quality_flags({"R2": 0.5, "Residual_RMS_Ohm": 50.0, "R_inf_Ohm": 10.0,
                           "R_Peak_1": 100.0, "Points_Dropped": 12})
    assert any("拟合优度低" in flag for flag in flags), flags
    assert any("残差偏大" in flag for flag in flags), flags
    assert any("裁剪丢点" in flag for flag in flags), flags


@pytest.mark.slow
def test_cli_invert_writes_csv_and_summary(tmp_workdir, capsys):
    template, _ = _template(tmp_workdir)
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv", r_ct=150.0 + 20 * i) for i in (1, 2)]
    out_dir = tmp_workdir / "out"

    code = drtcli.main(["invert", "--config", str(template),
                        "--input", *[str(p) for p in files], "--output", str(out_dir)])

    assert code == drtcli.EXIT_OK, capsys.readouterr().out
    assert (out_dir / "EIS-p-1_DRT.csv").exists()
    assert (out_dir / "EIS-p-2_DRT.csv").exists()

    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    assert list(summary["Filename"]) == ["EIS-p-1.csv", "EIS-p-2.csv"]
    assert {"Stage", "R_inf_Ohm", "Lambda", "R2", "Quality_Flags", "R_Peak_1"} <= set(summary.columns)
    assert (summary["Stage"] == "Charge (p)").all()


@pytest.mark.slow
def test_cli_invert_accepts_a_directory_and_reports_skipped_files(tmp_workdir, capsys):
    template, _ = _template(tmp_workdir)
    _write_spectrum(tmp_workdir / "EIS-p-1.csv")
    (tmp_workdir / "EIS-p-2.csv").write_text("这不是谱\n", encoding="utf-8")
    out_dir = tmp_workdir / "out"

    code = drtcli.main(["invert", "--config", str(template),
                        "--input", str(tmp_workdir), "--output", str(out_dir), "--quiet"])

    assert code == drtcli.EXIT_PARTIAL
    sheets = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx", sheet_name=None)
    assert "DRT_Summary" in sheets and len(sheets["DRT_Summary"]) == 1
    assert "Skipped" in sheets and sheets["Skipped"]["Filename"].tolist() == ["EIS-p-2.csv"]
    assert "解析失败" in sheets["Skipped"]["Reason"].iloc[0]


def test_cli_rejects_a_legacy_template(tmp_workdir, capsys):
    legacy = tmp_workdir / "Legacy.txt"
    legacy.write_text("[Core_Parameters]\nGlobal_Mode = Standard DRT\nUse_L0 = False\n", encoding="utf-8")
    _write_spectrum(tmp_workdir / "EIS-p-1.csv")

    code = drtcli.main(["invert", "--config", str(legacy),
                        "--input", str(tmp_workdir / "EIS-p-1.csv"),
                        "--output", str(tmp_workdir / "out")])

    assert code == drtcli.EXIT_FATAL
    assert "Schema_Version" in capsys.readouterr().err


def test_cli_fails_when_no_input_files(tmp_workdir, capsys):
    template, _ = _template(tmp_workdir)
    empty = tmp_workdir / "empty"
    empty.mkdir()

    code = drtcli.main(["invert", "--config", str(template), "--input", str(empty),
                        "--output", str(tmp_workdir / "out")])

    assert code == drtcli.EXIT_FATAL
    assert "没有找到可处理的 EIS 文件" in capsys.readouterr().err


def test_cli_inspect_prints_reader_notes(tmp_workdir, capsys):
    path = tmp_workdir / "gbk_sample.csv"
    path.write_bytes("频率/Hz,Z'/欧姆,-Z''/欧姆\n1000,10.0,1.5\n100,20.0,3.0\n".encode("gbk"))

    code = drtcli.main(["inspect", str(path)])
    out = capsys.readouterr().out

    assert code == drtcli.EXIT_OK
    assert "[OK]" in out and "2 点" in out
    assert "编码" in out and ("取反" in out or "符号" in out)


@pytest.mark.slow
def test_cli_and_gui_produce_identical_summary_rows(qapp, tmp_workdir):
    """钉死防漂移：同文件同配置下，CLI 与 GUI 批量模块的汇总行必须逐值一致。"""
    template, config = _template(tmp_workdir)
    source = _write_spectrum(tmp_workdir / "EIS-p-1.csv", fmt="%.17g")
    out_dir = tmp_workdir / "out"

    drtcli.main(["invert", "--config", str(template), "--input", str(source),
                 "--output", str(out_dir), "--quiet"])
    cli_row = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx").iloc[0].to_dict()

    gui_out = tmp_workdir / "gui_out"
    worker = BatchDRTWorker([str(source)], str(gui_out), "", config)
    worker.run()
    gui_row = pd.read_excel(gui_out / "Batch_DRT_Summary_Report.xlsx").iloc[0].to_dict()

    assert set(cli_row) == set(gui_row), (set(cli_row) ^ set(gui_row))
    for key in cli_row:
        cli_value, gui_value = cli_row[key], gui_row[key]
        if isinstance(cli_value, float):
            both_nan = np.isnan(cli_value) and np.isnan(gui_value)
            assert both_nan or cli_value == pytest.approx(gui_value, rel=1e-12), (key, cli_value, gui_value)
        else:
            assert cli_value == gui_value, key


def test_batch_summary_carries_quality_flags_for_a_poor_fit(qapp, tmp_workdir):
    """T4.2：拟合质量异常必须写进汇总表（而不是只在日志里一闪而过）。"""
    source = _write_spectrum(tmp_workdir / "EIS-p-1.csv")
    out_dir = tmp_workdir / "out"
    # 只用中间一小段频段 → 裁剪丢点 + 拟合质量下降，应当被标记
    config = DRTConfig(f_min=10.0, f_max=1000.0)

    worker = BatchDRTWorker([str(source)], str(out_dir), "", config)
    worker.run()

    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    flags = str(summary["Quality_Flags"].iloc[0])
    assert flags and flags != "nan", f"未记录质量标记: {flags!r}"
    assert "裁剪丢点" in flags, flags


def test_cli_survives_a_console_that_cannot_encode_the_messages(tmp_workdir, monkeypatch, capsys):
    """GBK 控制台无法编码 Ω / λ —— 实测这会打断整个批处理并让汇总表写不出来。

    注意：pytest 捕获的 stdout 是 UTF-8，所以这个场景必须显式构造一个 GBK 流才能覆盖到。
    """
    import io
    import sys

    template, _ = _template(tmp_workdir)
    source = _write_spectrum(tmp_workdir / "EIS-p-1.csv")
    out_dir = tmp_workdir / "out"

    buffer = io.BytesIO()
    gbk_stdout = io.TextIOWrapper(buffer, encoding="gbk", errors="strict")
    monkeypatch.setattr(sys, "stdout", gbk_stdout)
    try:
        code = drtcli.main(["invert", "--config", str(template), "--input", str(source),
                            "--output", str(out_dir)])
        gbk_stdout.flush()
    finally:
        monkeypatch.setattr(sys, "stdout", sys.__stdout__)

    assert code == drtcli.EXIT_OK, "GBK 控制台下应当正常跑完（不可编码字符降级为 ?）"
    assert (out_dir / "EIS-p-1_DRT.csv").exists()
    assert (out_dir / "Batch_DRT_Summary_Report.xlsx").exists(), "汇总表必须写出来"


@pytest.mark.slow
def test_cli_keeps_same_basenames_from_different_folders_apart(tmp_workdir):
    """A/EIS-p-1.csv 与 B/EIS-p-1.csv 是两个谱：不能互相跳过，也不能写同一个输出 CSV。"""
    template, _ = _template(tmp_workdir)
    (tmp_workdir / "A").mkdir()
    (tmp_workdir / "B").mkdir()
    first = _write_spectrum(tmp_workdir / "A" / "EIS-p-1.csv", r_ct=120.0)
    second = _write_spectrum(tmp_workdir / "B" / "EIS-p-1.csv", r_ct=300.0)
    out_dir = tmp_workdir / "out"

    code = drtcli.main(["invert", "--config", str(template),
                        "--input", str(first), str(second),
                        "--output", str(out_dir), "--quiet"])

    assert code == drtcli.EXIT_OK
    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    assert len(summary) == 2
    assert summary["Source_Path"].nunique() == 2
    assert set(summary["Curve_File"]) == {"EIS-p-1_1_DRT.csv", "EIS-p-1_2_DRT.csv"}
    for name in summary["Curve_File"]:
        assert (out_dir / name).exists(), name

    resumed = load_progress(out_dir, DRTConfig.from_file(template))
    assert resumed.usable is True, resumed.reason
    assert len(resumed.done_files) == 2
