# core/resume.py
"""断点续跑：从已有输出目录里读出"哪些谱已经做完了"，只补做剩下的。

设计取舍：

* **进度记录就是已有的汇总表**，不引入额外的状态文件 ——
  `DRT_Summary` 页里的已完成记录、`Skipped` 页的跳过记录（连同原因一起继承）。
  这样"取消后留下的部分汇总表"天然就是续跑的输入。
* **完成键优先用 `Source_Path`（输入文件全路径）**：同名但位于不同目录的谱不能互相
  冒充"已完成"。旧版本汇总表没有 `Source_Path` 列时退回 `Filename`（basename）兼容。
* **配置变了就拒绝续跑**：与 `Session_Parameters.txt` 快照比对，不一致时返回
  `usable=False`，由调用方整批重跑并提示。否则会把不同参数的结果混进同一张汇总表 ——
  这比慢一点危险得多。
* 汇总表里有行、但对应的曲线文件不存在 → 该文件视为**未完成**（可能上次写到一半），重新计算。
* `merge_rows` 给出**并集**并按 `Sequence` 排序（同一输入以本次结果为准；
  "同一输入"按 `Source_Path` 判断，旧表退回 `Filename`）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd

from core.config import DRTConfig
from core.reporting import skipped_record

SUMMARY_FILENAME = "Batch_DRT_Summary_Report.xlsx"
PARAMS_FILENAME = "Session_Parameters.txt"


@dataclass
class ResumeState:
    usable: bool
    # 完成键（新表为 Source_Path 全路径；旧表为 Filename）-> 汇总行
    done_files: dict = field(default_factory=dict)
    # [(Filename, Reason, Source_Path), ...]；旧表没有 Source_Path 时第三项为空串
    skipped: list = field(default_factory=list)
    reason: str = ""
    summary_path: str = ""
    config_matches: bool = True


def _read_sheet(path, sheet):
    try:
        frame = pd.read_excel(path, sheet_name=sheet)
    except Exception:
        return None
    return frame if isinstance(frame, pd.DataFrame) else None


def _text(value) -> str:
    """把表格单元格转成去空白的字符串；缺失值（None / NaN）视为空串。"""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:
        return ""
    return str(value).strip()


def row_key(row) -> str:
    """续跑/合并的唯一键：优先 Source_Path（全路径），旧表没有该列时退回 Filename。"""
    if not isinstance(row, dict):
        return ""
    source = _text(row.get("Source_Path", ""))
    if source:
        return os.path.abspath(source)
    return _text(row.get("Filename", ""))


def is_done(done_keys, path) -> bool:
    """输入文件是否已完成。

    `done_keys` 来自 `ResumeState.done_files`：新表是全路径键；旧表只有 basename。
    对旧表按 basename 兼容匹配（此时同名不同目录仍可能误判，见模块说明）。
    """
    if not done_keys:
        return False
    path = str(path)
    return (os.path.abspath(path) in done_keys
            or path in done_keys
            or os.path.basename(path) in done_keys)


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
        filename = _text(record.get("Filename", ""))
        key = row_key(record)
        if not key:
            continue
        curve_file = _text(record.get("Curve_File", ""))
        if curve_file:
            # 新表：实际写出的曲线文件名就在记录里（同名输入被加序号时也能找对文件）
            if not os.path.isfile(os.path.join(out_dir, curve_file)):
                dropped += 1
                continue
        elif csv_resolver is not None:
            try:
                if not os.path.isfile(str(csv_resolver(filename))):
                    dropped += 1
                    continue
            except Exception:
                dropped += 1
                continue
        done_files[key] = record

    skipped_frame = _read_sheet(summary_path, "Skipped")
    skipped = []
    if skipped_frame is not None and not skipped_frame.empty:
        for record in skipped_frame.to_dict(orient="records"):
            name = _text(record.get("Filename", ""))
            reason = _text(record.get("Reason", ""))
            source = _text(record.get("Source_Path", ""))
            if name or source:
                skipped.append((name or os.path.basename(source), reason, source))

    if not done_files:
        return ResumeState(usable=False, reason="上次没有成功完成的谱，按整批处理",
                           summary_path=summary_path, skipped=skipped)

    note = f"可续跑：已完成 {len(done_files)} 个谱"
    if dropped:
        note += f"（其中 {dropped} 个曲线文件缺失，将重新计算）"
    return ResumeState(usable=True, done_files=done_files, skipped=skipped,
                       reason=note, summary_path=summary_path)


def _is_path(text: str) -> bool:
    return bool(text) and (os.path.isabs(text)
                           or os.sep in text
                           or (os.altsep is not None and os.altsep in text)
                           or "/" in text)


def skipped_key(entry) -> str:
    """跳过记录的去重键：有 Source_Path 用全路径，否则退回 Filename（旧表）。"""
    name, _reason, source = skipped_record(entry)
    source = source.strip()
    if source:
        return os.path.abspath(source)
    return name.strip()


def merge_skipped(resumed_skipped, fresh_skipped, completed=None) -> list:
    """合并跳过清单：同一输入（Source_Path；旧表为 Filename）只保留一条（以**最新**为准）。

    为什么不是简单叠加：续跑会**重试**上次跳过的文件（用户可能已经把它修好了），
    如果它这次又失败，简单叠加就会在同一张 Skipped 页里出现两行同输入记录。
    同名但不同目录的输入（各有 Source_Path）是两条不同记录，不会被合并。

    `completed`：本次**成功**的文件集合（可给 Source_Path 或 Filename）。上次失败、本次
    成功的文件必须从 Skipped 里消失 —— 否则同一个文件会同时出现在 DRT_Summary 与
    Skipped 两张表里。返回的记录统一为 `(Filename, Reason, Source_Path)` 3 元组。
    """
    entries = [str(name).strip() for name in (completed or []) if str(name).strip()]
    done_paths = {os.path.abspath(name) for name in entries if _is_path(name)}
    done_bare = {name for name in entries if not _is_path(name)}

    def succeeded(name: str, source: str) -> bool:
        key = skipped_key((name, "", source))
        if not key:
            return False
        if _is_path(key):
            if os.path.abspath(key) in done_paths:
                return True
            # 旧调用方/旧表只给 basename 的情况（兼容）
            return os.path.basename(key) in done_bare
        # 旧表里只有 basename 的跳过项：任何同名的成功输入都算（无法再区分目录）
        return key in done_bare or any(os.path.basename(path) == key for path in done_paths)

    merged = {}
    for entry in list(resumed_skipped or []):
        name, reason, source = skipped_record(entry)
        key = skipped_key((name, reason, source))
        if key and not succeeded(name, source):
            merged[key] = (name, reason, source)
    for entry in list(fresh_skipped or []):
        name, reason, source = skipped_record(entry)
        key = skipped_key((name, reason, source))
        if key:
            merged[key] = (name, reason, source)
    # 旧表只有 basename 的记录，与本次带路径的同名记录不重复保留（保留带路径的那条）
    for key in [k for k in merged if _is_path(k)]:
        plain = os.path.basename(key)
        if plain in merged and not _is_path(plain):
            merged.pop(plain)
    return list(merged.values())


def merge_rows(resumed_rows, fresh_rows) -> list:
    """合并续跑记录与本次记录：同一**输入**（Source_Path；旧表为 Filename）以本次为准，按 Sequence 排序。"""
    merged = {}
    for row in list(resumed_rows or []):
        key = row_key(row)
        if key:
            merged[key] = dict(row)
    for row in list(fresh_rows or []):
        key = row_key(row)
        if key:
            merged[key] = dict(row)

    def sort_key(row):
        try:
            return (0, int(row.get("Sequence")))
        except (TypeError, ValueError):
            return (1, 0)

    return sorted(merged.values(), key=sort_key)
