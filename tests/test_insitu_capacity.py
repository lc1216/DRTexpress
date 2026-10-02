"""T2.6（续）：容量 / 活性物质质量 / 电流。

用户文档（README 与说明书）一直写着"活性物质质量 (Active Mass)、Manual Current (A)
（0 时自动从文件头解析）"以及"Impedance Evolution vs. Capacity (0 → Q_max → 0)"，
但代码里没有对应控件、也不解析文件头电流。这里把承诺补成真实功能。
"""

import numpy as np
import pandas as pd
import pytest

from modules.insitu_gcd import ModInSituGcd


def _write_gcd(path, seconds=3600, current_header=None, potential=3.5):
    lines = []
    if current_header is not None:
        lines.append(f"Current (A) = {current_header}")
    lines.append("Time/sec, Potential/V")
    n = 11
    for t in np.linspace(0.0, seconds, n):
        lines.append(f"{t:.6f}, {potential:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _prepared(tmp_workdir, files, mass_mg=1.0, manual_current=0.0):
    mod = ModInSituGcd()
    logs = []
    mod.log_ready.connect(logs.append)
    mod.raw_files = [str(p) for p in files]
    mod.spin_mass_mg.setValue(mass_mg)
    mod.spin_current.setValue(manual_current)
    mod._reconstruct_gcd()
    return mod, logs


def test_current_is_parsed_from_the_file_header(qapp, tmp_workdir, monkeypatch):
    path = _write_gcd(tmp_workdir / "GCD-p-1.csv", current_header="0.0001")
    monkeypatch.setattr("PyQt6.QtWidgets.QMessageBox.warning", staticmethod(lambda *a, **k: None))

    mod = ModInSituGcd()
    data, metadata = mod._read_chi_gcd_file(str(path))

    assert data.shape[1] == 2 and data.shape[0] == 11, "数值数据未被正确解析"
    assert metadata.get("current") == pytest.approx(1e-4), f"未解析文件头电流: {metadata}"


def test_specific_capacity_is_computed_analytically(qapp, tmp_workdir):
    """I = 1 mA、质量 2 mg、3600 s → 1 mAh / 0.002 g = 500 mAh/g。"""
    path = _write_gcd(tmp_workdir / "GCD-p-1.csv", seconds=3600, current_header="0.001")
    mod, _ = _prepared(tmp_workdir, [path], mass_mg=2.0)

    frame = mod.merged_df
    assert "Capacity_mAh_g" in frame.columns
    assert frame["Capacity_mAh_g"].iloc[-1] == pytest.approx(500.0, rel=1e-6)
    assert frame["Capacity_mAh_g"].iloc[0] == pytest.approx(0.0)
    assert frame["Capacity_mAh_g"].is_monotonic_increasing


def test_manual_current_overrides_the_header(qapp, tmp_workdir):
    path = _write_gcd(tmp_workdir / "GCD-p-1.csv", seconds=3600, current_header="0.001")
    mod, _ = _prepared(tmp_workdir, [path], mass_mg=1.0, manual_current=0.002)

    assert mod.merged_df["Capacity_mAh_g"].iloc[-1] == pytest.approx(2000.0, rel=1e-6)
    assert mod.merged_df["Current_A"].iloc[0] == pytest.approx(0.002)


def test_capacity_coordinate_returns_towards_zero_after_a_matched_discharge(qapp, tmp_workdir):
    """充电 3600 s 再放电 3600 s（同电流）→ 容量坐标应回到 0 附近。"""
    charge = _write_gcd(tmp_workdir / "GCD-p-1.csv", seconds=3600, current_header="0.001")
    discharge = _write_gcd(tmp_workdir / "GCD-n-1.csv", seconds=3600, current_header="0.001")
    mod, _ = _prepared(tmp_workdir, [charge, discharge], mass_mg=1.0)

    frame = mod.merged_df
    charge_part = frame[frame["Segment"].str.contains("Charge")]
    discharge_part = frame[frame["Segment"].str.contains("Discharge")]
    assert charge_part["Capacity_mAh_g"].iloc[-1] == pytest.approx(1000.0, rel=1e-6)
    assert discharge_part["Capacity_mAh_g"].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_missing_current_leaves_capacity_empty_instead_of_zero(qapp, tmp_workdir):
    path = _write_gcd(tmp_workdir / "GCD-p-1.csv", current_header=None)
    mod, _ = _prepared(tmp_workdir, [path], manual_current=0.0)

    assert mod.merged_df["Capacity_mAh_g"].isna().all(), "没有电流信息时不得把容量写成 0"


def test_capacity_axis_mode_is_offered_and_labelled(qapp, tmp_workdir):
    path = _write_gcd(tmp_workdir / "GCD-p-1.csv", current_header="0.001")
    mod, _ = _prepared(tmp_workdir, [path], mass_mg=1.0)

    modes = [mod.dd_x_axis.itemText(i) for i in range(mod.dd_x_axis.count())]
    assert any("Capacity" in mode for mode in modes), f"未提供容量横轴: {modes}"

    for i, mode in enumerate(modes):
        if "Capacity" in mode:
            mod.dd_x_axis.setCurrentIndex(i)
    mod._refresh_plot()
    assert "mAh/g" in mod.ax.get_xlabel(), mod.ax.get_xlabel()
