"""T1.5：批处理跳过的文件必须可追溯。

原实现里"行数不足 / 解析不出矩阵"的文件被静默 continue，用户只知道"成功 N 个"，
不知道少了谁、为什么少——这也正是原位映射错配的温床。
"""

import numpy as np
import pandas as pd

from core.config import DRTConfig
from modules.drt_batch import BatchDRTWorker


def _write_good_eis(path):
    f = np.logspace(5, -2, 45)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1j * w * 5e-7
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.8e")
    return path


def test_skipped_files_are_reported_with_reasons(qapp, tmp_workdir):
    good = _write_good_eis(tmp_workdir / "EIS-p-1.csv")

    short = tmp_workdir / "EIS-p-2.csv"          # 只有 3 行，不足以反演
    np.savetxt(short, np.array([[1.0, 2.0, 3.0]] * 3), delimiter=",")

    garbage = tmp_workdir / "EIS-p-3.csv"        # 完全解析不出数值
    garbage.write_text("this is not a spectrum\nnor is this\n", encoding="utf-8")

    out_dir = tmp_workdir / "out"
    worker = BatchDRTWorker([str(good), str(short), str(garbage)], str(out_dir), "RUN", DRTConfig())
    completions = []
    worker.work_done.connect(lambda *args: completions.append(args))
    worker.run()

    assert completions, "未发出完成信号"
    success_count, summary_path, skipped = completions[0]
    assert success_count == 1, f"成功数应为 1，实际 {success_count}"
    assert {name for name, _, *_ in skipped} == {"EIS-p-2.csv", "EIS-p-3.csv"}, (
        f"跳过清单不完整: {skipped}"
    )
    assert all(reason for _, reason, *_ in skipped), "每个跳过项都必须带原因"

    sheets = pd.read_excel(summary_path, sheet_name=None)
    assert "Skipped" in sheets, f"汇总大表缺少 Skipped 记录页: {list(sheets)}"
    assert len(sheets["Skipped"]) == 2
    assert "DRT_Summary" in sheets, "汇总大表必须有 DRT_Summary 页（原位模块按首页读取）"
