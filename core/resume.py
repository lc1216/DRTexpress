# core/resume.py
"""断点续跑：从已有输出目录里读出"哪些谱已经做完了"，只补做剩下的。

设计取舍：

* **进度记录就是已有的汇总表**，不引入额外的状态文件 ——
  `DRT_Summary` 页里的文件名 = 已完成，`Skipped` 页 = 已跳过（连同原因一起继承）。
  这样"取消后留下的部分汇总表"天然就是续跑的输入。
* **配置变了就拒绝续跑**：与 `Session_Parameters.txt` 快照比对，不一致时返回
  `usable=False`，由调用方整批重跑并提示。否则会把不同参数的结果混进同一张汇总表 ——
  这比慢一点危险得多。
* 汇总表里有行、但对应的曲线文件不存在 → 该文件视为**未完成**（可能上次写到一半），重新计算。
* `merge_rows` 给出**并集**并按 `Sequence` 排序（同一文件名以本次结果为准）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd

from core.config import DRTConfig

SUMMARY_FILENAME = "Batch_DRT_Summary_Report.xlsx"
PARAMS_FILENAME = "Session_Parameters.txt"


@dataclass
class ResumeState:
    usable: bool
    done_files: dict = field(default_factory=dict)     # filename -> 汇总行
    skipped: list = field(default_factory=list)        # [(filename, reason), ...]
    reason: str = ""
    summary_path: str = ""
    config_matches: bool = True


def _read_sheet(path, sheet):
    try:
        frame = pd.read_excel(path, sheet_name=sheet)
    except Exception:
        return None
    return frame if isinstance(frame, pd.DataFrame) else None


def load_progress(out_dir, config: DRTConfig, csv_resolver=None) -> ResumeState:
    """读出可续跑的进度。

    `csv_resolver(filename) -> path`：可选，用来确认该谱的曲线文件真的存在
    （汇总表有行但文件缺失时，该谱会被视为未完成）。
    """
    out_dir = str(out_dir)
    summary_path = os.path.join(out_dir, SUMMARY_FILENAME)
    if not os.path.isfile(summary_path):
        return ResumeState(usable=False, reason="该目录还没有汇总表，按整批处理",
                           summary_path=summary_path)

    # 配置快照比对：不一致就不续跑（避免把不同参数的结果混在一张表里）。
    # 快照**缺失**同样拒绝：旧版本/手工拷来的汇总表没有参数记录，无法判断是否同参数，
    # 早先这种情况直接续跑，正好允许了"混参数成一张表"。
    params_path = os.path.join(out_dir, PARAMS_FILENAME)
    if not os.path.isfile(params_path):
        return ResumeState(
            usable=False,
            reason=f"缺少配置快照 {PARAMS_FILENAME}，无法确认与上次同参数，按整批重跑",
            summary_path=summary_path, config_matches=False,
        )
    try:
        previous = DRTConfig.from_file(params_path)
    except Exception as exc:
        return ResumeState(usable=False, reason=f"上次的配置快照无法读取（{exc}），按整批处理",
                           summary_path=summary_path, config_matches=False)
    if previous != config:
        differences = sorted(
            name for name, old_value in previous.to_dict().items()
            if old_value != config.to_dict().get(name)
        )
        detail = f"（变化字段: {', '.join(differences[:5])}）" if differences else ""
        return ResumeState(
            usable=False,
            reason=f"配置与上次不同{detail}，为避免混入不同参数的结果，按整批重跑",
            summary_path=summary_path, config_matches=False,
        )

    summary = _read_sheet(summary_path, "DRT_Summary")
    if summary is None or summary.empty:
        return ResumeState(usable=False, reason="汇总表为空，按整批处理",
                           summary_path=summary_path)

    done_files, dropped = {}, 0
    for record in summary.to_dict(orient="records"):
        filename = str(record.get("Filename", "")).strip()
        if not filename:
            continue
        if csv_resolver is not None:
            try:
                if not os.path.isfile(str(csv_resolver(filename))):
                    dropped += 1
                    continue
            except Exception:
                dropped += 1
                continue
        done_files[filename] = record

    skipped_frame = _read_sheet(summary_path, "Skipped")
    skipped = []
    if skipped_frame is not None and not skipped_frame.empty:
        for record in skipped_frame.to_dict(orient="records"):
            name = str(record.get("Filename", "")).strip()
            reason = str(record.get("Reason", "")).strip()
            if name:
                skipped.append((name, reason))

    if not done_files:
        return ResumeState(usable=False, reason="上次没有成功完成的谱，按整批处理",
                           summary_path=summary_path, skipped=skipped)

    note = f"可续跑：已完成 {len(done_files)} 个谱"
    if dropped:
        note += f"（其中 {dropped} 个曲线文件缺失，将重新计算）"
    return ResumeState(usable=True, done_files=done_files, skipped=skipped,
                       reason=note, summary_path=summary_path)


def merge_skipped(resumed_skipped, fresh_skipped, completed=None) -> list:
    """合并跳过清单：同一文件名只保留一条（以**最新**的原因为准）。

    为什么不是简单叠加：续跑会**重试**上次跳过的文件（用户可能已经把它修好了），
    如果它这次又失败，简单叠加就会在同一张 Skipped 页里出现两行同名记录。

    `completed`：本次**成功**的文件名集合。上次失败、本次成功的文件必须从 Skipped 里
    消失 —— 否则同一个文件会同时出现在 DRT_Summary 与 Skipped 两张表里。
    """
    done = {str(name).strip() for name in (completed or []) if str(name).strip()}
    merged = {}
    for name, reason in list(resumed_skipped or []):
        key = str(name).strip()
        if key and key not in done:
            merged[key] = (key, reason)
    for name, reason in list(fresh_skipped or []):
        key = str(name).strip()
        if key:
            merged[key] = (key, reason)
    return list(merged.values())


def merge_rows(resumed_rows, fresh_rows) -> list:
    """合并续跑记录与本次记录：同一文件名以**本次**为准，按 Sequence 排序。"""
    merged = {}
    for row in list(resumed_rows or []):
        name = str(row.get("Filename", "")).strip()
        if name:
            merged[name] = dict(row)
    for row in list(fresh_rows or []):
        name = str(row.get("Filename", "")).strip()
        if name:
            merged[name] = dict(row)

    def sort_key(row):
        try:
            return (0, int(row.get("Sequence")))
        except (TypeError, ValueError):
            return (1, 0)

    return sorted(merged.values(), key=sort_key)
