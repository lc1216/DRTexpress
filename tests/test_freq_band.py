"""T1.4：频段裁剪必须"要么说清楚、要么报错"，不能静默忽略或静默丢点。

原实现：
    mask = (freq >= f_min) & (freq <= f_max)
    if np.sum(mask) >= 5:      # 少于 5 点 → 静默完全不裁剪
        ...
另外单谱面板的门槛是 10 点，与引擎的 5 点不一致。
"""

import numpy as np
import pandas as pd
import pytest

from core.config import DRTConfig
from core.inversion import invert
from modules.drt_batch import BatchDRTWorker

TAU = np.logspace(-4, 3, 120)


def _spectrum(f_min=1e5, f_max=1e-2, n=40):
    f = np.logspace(np.log10(f_min), np.log10(f_max), n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1j * w * 5e-7
    return np.column_stack([f, Z.real, Z.imag])


def test_band_leaving_too_few_points_raises_instead_of_silently_ignoring():
    """裁剪后点数不足时，必须报错——原来会静默改用全频段，结果与用户设定不符。"""
    data = _spectrum()
    with pytest.raises(ValueError) as excinfo:
        invert(data[:, 0], data[:, 1] + 1j * data[:, 2], DRTConfig(f_min=1e-8, f_max=1e-9))
    assert "频段" in str(excinfo.value) or "点数" in str(excinfo.value), str(excinfo.value)


def test_band_trimming_reports_how_many_points_were_used_and_dropped():
    """裁剪生效时，返回值必须如实报告用了多少点、丢了多少点（可追溯）。"""
    data = _spectrum()  # 1e5 → 1e-2 Hz 共 40 点，f >= 1 Hz 的是 28 点
    res = invert(data[:, 0], data[:, 1] + 1j * data[:, 2], DRTConfig(f_min=1.0, f_max=1e9))

    assert res.n_points_used == 28, res.n_points_used
    assert res.n_points_dropped == 12, res.n_points_dropped


def test_batch_summary_records_point_counts(qapp, tmp_workdir):
    """批处理汇总必须把点数记账写进表里，便于排查"为什么这谱不对"。"""
    csv = tmp_workdir / "EIS-p-1.csv"
    np.savetxt(csv, _spectrum(), delimiter=",", fmt="%.8e")

    worker = BatchDRTWorker([str(csv)], str(tmp_workdir / "out"), "RUN",
                            DRTConfig(f_min=1.0, f_max=1e9))
    completions = []
    worker.work_done.connect(lambda *args: completions.append(args))
    worker.run()

    _, summary_path, _ = completions[0]
    df = pd.read_excel(summary_path, sheet_name="DRT_Summary")
    assert df["Points_Used"].iloc[0] == 28
    assert df["Points_Dropped"].iloc[0] == 12
