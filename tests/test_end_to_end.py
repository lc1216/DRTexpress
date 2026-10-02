"""端到端回归：批处理流水线 → 汇总大表 → 原位模块挂接。

钉住三处跨模块契约：
1. 汇总大表的首页必须仍是原位模块 `pd.read_excel` 默认读取的那一页
   （T1.5 把 sheet 改名为 DRT_Summary，并新增 Skipped 页）。
2. 挂接后动力学列必须是真实有限值（T1.3 之后不再有编造占位值）。
3. 配置一律经由 `DRTConfig`（T2.1/T2.2 之后不再有第二套参数表示）。
"""

import numpy as np
import pandas as pd
import pytest

from core.config import DRTConfig
from modules.drt_batch import BatchDRTWorker
from modules.insitu_gcd import ModInSituGcd

TEMPLATE = DRTConfig(
    mode="Standard DRT",
    framework="Discrete Regularization",
    data_used="Combined Re-Im Data",
    reg_kernel="Elastic Net",
    sparsity_alpha=0.15,
    deriv_order="2nd-order",
    use_edge=True,
    use_gcv=True,
    density=20,
    tau_ext=1000.0,
    peak_deconv_enabled=True,
    peak_tau_positions=(0.001, 0.01),
)


def _write_spectrum(path, r_ct):
    f = np.logspace(5, -2, 45)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / r_ct + 1j * w * 1e-4) + 1j * w * 5e-7
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.8e")
    return path


def test_batch_to_insitu_pipeline_produces_real_kinetic_values(qapp, tmp_workdir):
    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv", 150.0 + 30 * i) for i in (1, 2, 3)]
    out_dir = tmp_workdir / "DRT_Results"

    worker = BatchDRTWorker([str(p) for p in files], str(out_dir), "", TEMPLATE)
    completions = []
    worker.work_done.connect(lambda *args: completions.append(args))
    worker.run()

    success_count, summary_path, skipped = completions[0]
    assert success_count == 3 and not skipped, (success_count, skipped)

    # 1) 汇总表首页仍是原位模块默认读取的那一页
    default_sheet = pd.read_excel(summary_path)
    assert "R_Peak_1" in default_sheet.columns and "R_Peak_2" in default_sheet.columns

    # 2) 原位模块挂接后必须是真实有限值。
    #    一个 GCD 分段对应一次 EIS 测量（这是真实工作流），因此给 3 段 GCD-p-1..3。
    mod = ModInSituGcd()
    mod.merged_df = pd.DataFrame(
        {
            "Time_s": [0.0, 3600.0, 7200.0],
            "Time_h": [0.0, 1.0, 2.0],
            "Voltage_V": [3.0, 3.5, 4.0],
            "Segment": ["Charge_1", "Charge_2", "Charge_3"],
            "File": ["GCD-p-1.csv", "GCD-p-2.csv", "GCD-p-3.csv"],
        }
    )
    mod.drt_folder = str(out_dir)
    mod._link_drt_peak_evolution()

    df = mod.drt_mapped_df
    assert df is not None and len(df) == 3, f"按键匹配后应有 3 行: {df}"
    assert dict(zip(df["Source"], df["Voltage_V"])) == {
        "EIS-p-1.csv": 3.0, "EIS-p-2.csv": 3.5, "EIS-p-3.csv": 4.0,
    }, "电压与谱没有按键一一对应"

    kinetic = df[["R_Total_Pol_Ohm", "R_ct_Ohm", "R_SEI_Ohm", "R_diff_Ohm", "R_ct_Ratio"]]
    assert np.isfinite(kinetic.to_numpy(dtype=float)).all(), f"动力学列出现非有限值: {kinetic}"
    assert (df["R_Total_Pol_Ohm"] > 0).all(), "总极化阻抗应为正"
    assert df["R_ct_Ratio"].between(0.0, 1.0).all(), f"R_ct/R_pol 比例越界: {df['R_ct_Ratio'].tolist()}"

    # 3) 各分峰列也必须是有限值（分峰追踪生效）
    for column in ("R_Peak_1", "R_Peak_2"):
        assert np.isfinite(df[column].to_numpy(dtype=float)).all(), f"{column} 含非有限值"
