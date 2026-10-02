"""T2.6：原位模块的键连接与峰归属。

两个必须成立的行为：
1. DRT 结果与 GCD 分段**按文件名键（阶段 + 序号）连接**，不再用 `idx % len(segments)`
   ——后者在行数不等时会把电压/时间张冠李戴，甚至把充放电标反，静默产出错误结论。
2. 峰 → 物理量（R_SEI / R_ct / R_diff）的归属必须可配置、可追溯，而不是写死"第 2 个峰就是 R_ct"。
"""

import numpy as np
import pandas as pd
import pytest

from modules.insitu_gcd import ModInSituGcd


def _summary(rows):
    """rows: [(Filename, {列: 值}), ...]"""
    records = []
    for filename, values in rows:
        record = {"Filename": filename, "R_inf_Ohm": 3.0}
        record.update(values)
        records.append(record)
    return pd.DataFrame(records)


def _gcd_frame(segments):
    """segments: [(Segment 标签, File 名, Voltage)]"""
    frames = []
    for label, filename, voltage in segments:
        frames.append(pd.DataFrame({
            "Time_s": [0.0, 10.0],
            "Time_h": [0.0, 10.0 / 3600.0],
            "Voltage_V": [voltage - 0.1, voltage],
            "Segment": [label, label],
            "File": [filename, filename],
        }))
    return pd.concat(frames, ignore_index=True)


def _link(tmp_workdir, summary_rows, segments, peaks=None):
    (tmp_workdir / "tmp").mkdir(exist_ok=True)
    mod = ModInSituGcd()
    logs = []
    mod.log_ready.connect(logs.append)
    mod.merged_df = _gcd_frame(segments)
    if peaks is not None:
        mod.set_peak_assignment(**peaks)
    summary = _summary(summary_rows)
    summary.to_excel(tmp_workdir / "Batch_DRT_Summary_Report.xlsx", index=False)
    mod.drt_folder = str(tmp_workdir)
    mod._link_drt_peak_evolution()
    return mod, logs


def test_rows_are_matched_by_filename_key_not_by_position(qapp, tmp_workdir):
    """汇总表行序被打乱时，每行仍必须绑定到它自己的那一段 GCD。"""
    mod, logs = _link(
        tmp_workdir,
        [("EIS-p-3.csv", {}), ("EIS-p-1.csv", {}), ("EIS-p-2.csv", {})],
        [("Charge_1", "GCD-p-1.csv", 3.0), ("Charge_2", "GCD-p-2.csv", 3.5), ("Charge_3", "GCD-p-3.csv", 4.0)],
    )

    df = mod.drt_mapped_df
    assert df is not None and len(df) == 3
    by_source = dict(zip(df["Source"], df["Voltage_V"]))
    assert by_source["EIS-p-1.csv"] == pytest.approx(3.0)
    assert by_source["EIS-p-2.csv"] == pytest.approx(3.5)
    assert by_source["EIS-p-3.csv"] == pytest.approx(4.0)


def test_charge_and_discharge_rows_keep_their_own_labels(qapp, tmp_workdir):
    """p/n 混排时，充放电标记必须跟随各自文件名，不能跟着行号走。"""
    mod, _ = _link(
        tmp_workdir,
        [("EIS-n-1.csv", {}), ("EIS-p-1.csv", {})],
        [("Charge_1", "GCD-p-1.csv", 3.0), ("Discharge_1", "GCD-n-1.csv", 2.0)],
    )

    df = mod.drt_mapped_df
    flags = dict(zip(df["Source"], df["Is_Discharge"]))
    assert not flags["EIS-p-1.csv"], "充电谱被标成了放电"
    assert flags["EIS-n-1.csv"], "放电谱被标成了充电"


def test_unmatched_rows_are_dropped_and_reported(qapp, tmp_workdir):
    """汇总表里存在没有对应 GCD 段的谱时：丢掉该行并明确报告，而不是硬塞一个段落。"""
    mod, logs = _link(
        tmp_workdir,
        [("EIS-p-1.csv", {}), ("EIS-p-9.csv", {})],
        [("Charge_1", "GCD-p-1.csv", 3.0)],
    )

    df = mod.drt_mapped_df
    assert df is not None and len(df) == 1
    assert df["Source"].iloc[0] == "EIS-p-1.csv"
    assert any("EIS-p-9.csv" in msg for msg in logs), f"未报告无法匹配的行: {logs}"


def test_no_match_at_all_reports_instead_of_producing_wrong_numbers(qapp, tmp_workdir):
    mod, logs = _link(
        tmp_workdir,
        [("EIS-p-7.csv", {})],
        [("Charge_1", "GCD-p-1.csv", 3.0)],
    )

    assert mod.drt_mapped_df is None, "匹配不到时不应产出任何看似正确的映射"
    assert any("无法匹配" in msg or "未匹配" in msg for msg in logs), logs


def test_peak_assignment_is_configurable(qapp, tmp_workdir):
    """峰归属可配置：把 R_SEI/R_ct/R_diff 指到不同峰列，输出必须跟着改。"""
    summary_rows = [
        ("EIS-p-1.csv", {"R_Peak_1": 10.0, "R_Peak_2": 20.0, "R_Peak_3": 30.0, "R_diff_phys_Ohm": 0.0})
    ]
    mod, _ = _link(
        tmp_workdir, summary_rows, [("Charge_1", "GCD-p-1.csv", 3.0)],
        peaks={"sei": "R_Peak_3", "ct": "R_Peak_1", "diff": "R_Peak_2"},
    )

    row = mod.drt_mapped_df.iloc[0]
    assert row["R_SEI_Ohm"] == pytest.approx(30.0)
    assert row["R_ct_Ohm"] == pytest.approx(10.0)
    assert row["R_diff_Ohm"] == pytest.approx(20.0)
    assert row["R_Total_Pol_Ohm"] == pytest.approx(60.0)


def test_default_peak_assignment_keeps_the_documented_convention(qapp, tmp_workdir):
    """默认归属保持既有约定（峰1→SEI、峰2→CT），但现在是显式可见的。"""
    summary_rows = [
        ("EIS-p-1.csv", {"R_Peak_1": 10.0, "R_Peak_2": 20.0, "R_Peak_3": 30.0, "R_diff_phys_Ohm": 0.0})
    ]
    mod, _ = _link(tmp_workdir, summary_rows, [("Charge_1", "GCD-p-1.csv", 3.0)])

    row = mod.drt_mapped_df.iloc[0]
    assert row["R_SEI_Ohm"] == pytest.approx(10.0)
    assert row["R_ct_Ohm"] == pytest.approx(20.0)
    assert row["R_diff_Ohm"] == pytest.approx(30.0)


def test_peak_assignment_is_recorded_for_traceability(qapp, tmp_workdir):
    mod, logs = _link(
        tmp_workdir,
        [("EIS-p-1.csv", {"R_Peak_1": 10.0, "R_Peak_2": 20.0})],
        [("Charge_1", "GCD-p-1.csv", 3.0)],
    )
    assert mod.peak_assignment["ct"] == "R_Peak_2"
    assert mod.peak_assignment["sei"] == "R_Peak_1"
    assert any("峰归属" in msg for msg in logs), logs
