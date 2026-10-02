"""T1.3：缺失分峰结果时，动力学阻抗必须留空（NaN），不得编造占位数值。

原实现在汇总表没有 R_Peak_* 列时塞入 r_pol=1.0 / r_ct=0.5 / r_sei=0.2 / r_diff=0.3，
这些数字随后照常进入图形与导出的 Excel，使用者无法分辨真假。
"""

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtWidgets import QFileDialog

from modules.insitu_gcd import ModInSituGcd

KINETIC_COLUMNS = ["R_Total_Pol_Ohm", "R_ct_Ohm", "R_SEI_Ohm", "R_diff_Ohm", "R_ct_Ratio"]


def _write_summary_without_peak_columns(folder):
    pd.DataFrame(
        {"Filename": ["EIS-p-1.csv"], "R_inf_Ohm": [3.2], "L0_uH": [0.0]}
    ).to_excel(folder / "Batch_DRT_Summary_Report.xlsx", index=False)


def _merged_gcd_df():
    return pd.DataFrame(
        {
            "Time_s": [0.0, 10.0, 20.0],
            "Time_h": [0.0, 10.0 / 3600.0, 20.0 / 3600.0],
            "Voltage_V": [2.0, 2.5, 3.0],
            "Segment": ["Charge_1", "Charge_1", "Charge_1"],
            "File": ["GCD-p-1.csv"] * 3,
        }
    )


def test_missing_peak_columns_produce_nan_instead_of_fabricated_values(qapp, tmp_workdir):
    _write_summary_without_peak_columns(tmp_workdir)

    mod = ModInSituGcd()
    logs = []
    mod.log_ready.connect(logs.append)
    mod.merged_df = _merged_gcd_df()
    mod.drt_folder = str(tmp_workdir)

    mod._link_drt_peak_evolution()

    df = mod.drt_mapped_df
    assert df is not None and len(df) > 0, "未生成映射结果"
    kinetic = df[KINETIC_COLUMNS]
    assert kinetic.isna().all().all(), (
        f"缺失分峰结果时不得写入编造数值，实际得到: {kinetic.to_dict('records')}"
    )
    assert any("分峰" in msg for msg in logs), f"未提示动力学阻抗不可用: {logs}"


def test_peak_columns_are_used_as_is_without_inventing_extra_components(qapp, tmp_workdir):
    """回归钉子：只有 1 个分峰列时，不得凭空多出扩散阻抗等分量。"""
    pd.DataFrame(
        {
            "Filename": ["EIS-p-1.csv"],
            "R_inf_Ohm": [3.2],
            "R_Peak_1": [55.0],
            "R_Peak_1_Err": [2.0],
        }
    ).to_excel(tmp_workdir / "Batch_DRT_Summary_Report.xlsx", index=False)

    mod = ModInSituGcd()
    mod.merged_df = _merged_gcd_df()
    mod.drt_folder = str(tmp_workdir)
    mod._link_drt_peak_evolution()

    df = mod.drt_mapped_df
    assert np.isclose(df["R_Total_Pol_Ohm"].iloc[0], 55.0), "总极化阻抗应为各分峰之和"
    assert np.isclose(df["R_ct_Ohm"].iloc[0], 55.0), "单峰时 R_ct 取该峰"
    assert np.isclose(df["R_diff_Ohm"].iloc[0], 0.0), "汇总表没有扩散项时不得给出非零扩散阻抗"


@pytest.mark.parametrize(
    "view_name",
    ["Kinetic Impedance Evolution", "Kinetic Resistance Ratios"],
)
def test_kinetic_views_explain_missing_data_instead_of_drawing_nothing(qapp, tmp_workdir, view_name):
    """动力学曲线不可用时必须在画布上说明原因，而不是画出一张空图。"""
    _write_summary_without_peak_columns(tmp_workdir)

    mod = ModInSituGcd()
    mod.merged_df = _merged_gcd_df()
    mod.drt_folder = str(tmp_workdir)
    mod._link_drt_peak_evolution()

    for i in range(mod.dd_plot_mode.count()):
        if view_name in mod.dd_plot_mode.itemText(i):
            mod.dd_plot_mode.setCurrentIndex(i)
            break
    mod._refresh_plot()

    texts = [t.get_text() for t in mod.ax.texts]
    assert any("unavailable" in text.lower() or "no deconvolution" in text.lower() for text in texts), (
        f"[{view_name}] 数据不可用时未给出任何说明: {texts}"
    )


def test_export_warns_when_kinetic_data_is_unavailable(qapp, tmp_workdir, monkeypatch, no_blocking_dialogs):
    """导出时若动力学列为空，必须明确告警（而不是让用户以为拿到了数据）。"""
    _write_summary_without_peak_columns(tmp_workdir)
    target = tmp_workdir / "InSitu_Batch_Evolution.xlsx"

    mod = ModInSituGcd()
    logs = []
    mod.log_ready.connect(logs.append)
    mod.merged_df = _merged_gcd_df()
    mod.drt_folder = str(tmp_workdir)
    mod._link_drt_peak_evolution()

    logs.clear()  # 只关心导出环节自己的告警
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    mod._export_merged_data()

    assert target.exists(), "导出文件未生成"
    assert any("留空" in msg or "不可用" in msg for msg in logs), f"导出时未告警动力学数据为空: {logs}"
