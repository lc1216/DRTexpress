# core/reporting.py
"""批处理结果的行构造与汇总表落盘（GUI 与命令行共用，避免两处漂移）。

调用方必须知道的事实：

* `parse_stage_key(filename)` 把文件名解析成 `(阶段, 序号)`：
  阶段 0=充电(p) / 1=放电(n) / 2=其他；无法解析时序号为 `None`。
* `summary_row(result, filename, sequence)` 产出一行汇总数据，列名固定；
  GUI 的批量模块与 `drtcli` 都用它，因此两边的汇总表逐列一致。
* `write_summary_workbook(rows, skipped, path)` 写 `DRT_Summary`（首页）+ 可选 `Skipped` 页；
  **`DRT_Summary` 必须始终是第一页**，原位模块按首页读取。
"""

from __future__ import annotations

import os
import re

import pandas as pd

_STAGE_PATTERN = re.compile(r'eis[\-_]?([pn])?[\-_]?(\d+)', re.IGNORECASE)
_ANY_NUMBER = re.compile(r'(\d+)')

STAGE_LABELS = {0: "Charge (p)", 1: "Discharge (n)", 2: "Unknown"}


def parse_stage_key(filename) -> tuple:
    """(阶段, 序号)：0=充电 / 1=放电 / 2=其他；解析不到序号时为 None。"""
    name = os.path.basename(str(filename or "")).strip()

    match = _STAGE_PATTERN.search(name)
    if match:
        direction = (match.group(1) or "").lower()
        stage = 0 if direction == "p" else (1 if direction == "n" else 2)
        return stage, int(match.group(2))

    match = _ANY_NUMBER.search(name)
    if match:
        return 2, int(match.group(1))
    return 2, None


def summary_row(result, filename, sequence: int) -> dict:
    """把一次反演结果整理成汇总表的一行（列名与顺序即契约）。"""
    stage, stage_index = parse_stage_key(filename)
    row = {
        "Sequence": int(sequence),
        "Stage": STAGE_LABELS.get(stage, "Unknown"),
        "Stage_Index": stage_index,
        "Filename": os.path.basename(str(filename)),
        "R_inf_Ohm": result.R_inf,
        "L0_uH": result.L_0 * 1e6,
        "C0_F": result.C_0,
        "R_diff_phys_Ohm": result.R_diff,
        "Lambda": result.lam,
        "Points_Used": result.n_points_used,
        "Points_Dropped": result.n_points_dropped,
        "Residual_RMS_Ohm": result.diagnostics.get("residual_rms"),
        "R2": result.diagnostics.get("r2"),
    }
    if result.peaks:
        row.update(result.peaks)
    row["Quality_Flags"] = "; ".join(quality_flags(row))
    return row


def quality_flags(row: dict, r2_warn: float = 0.99, rms_fraction_warn: float = 0.05) -> list:
    """给一行汇总数据打质量标记（空列表 = 无异常）。

    判据刻意保守且都可解释：
    * `R2` 低于阈值 → 拟合优度不足；
    * 残差 RMS 超过总阻抗的 `rms_fraction_warn` → 残差量级不合常理；
    * 频段裁剪丢点 → 提示（不算错误，但要让人看见）。
    """
    flags = []
    r2 = row.get("R2")
    rms = row.get("Residual_RMS_Ohm")
    total = (row.get("R_inf_Ohm") or 0.0) + sum(
        row[key] for key in row if key.startswith("R_Peak_") and not key.endswith("_Err")
    )
    if r2 is not None and r2 == r2 and r2 < r2_warn:
        flags.append(f"拟合优度低(R2={r2:.4f})")
    if rms is not None and rms == rms and total > 0 and rms > rms_fraction_warn * total:
        flags.append(f"残差偏大(RMS={rms:.3g}Ω)")
    if row.get("Points_Dropped"):
        flags.append(f"裁剪丢点({row['Points_Dropped']})")
    return flags


def write_summary_workbook(rows, skipped, path) -> str:
    """写汇总表；`DRT_Summary` 永远是第一页（原位模块按首页读取）。"""
    rows = list(rows or [])
    skipped = list(skipped or [])
    if not rows and not skipped:
        return ""
    with pd.ExcelWriter(str(path)) as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="DRT_Summary", index=False)
        if skipped:
            pd.DataFrame(skipped, columns=["Filename", "Reason"]).to_excel(
                writer, sheet_name="Skipped", index=False
            )
    return str(path)
