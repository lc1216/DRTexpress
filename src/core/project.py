# core/project.py
"""把输出目录升级成"项目"：可验证、可重跑、可对比。

一个项目 = 输出目录 + 一份机器可读的 `Project_Manifest.json`：

* **验证** `verify_project()`：参数是否与当前一致、产物是否齐全、清单版本是否兼容；
  git 提交变了只给**警告**（结果可能不同，但不是错误）；
* **重跑** `plan_rerun()`：拿回当初的配置与输入文件（清单里记的是绝对路径），
  重跑就是一条命令 —— `drtcli project rerun <dir>`；
* **对比** `compare_projects()`：两个项目逐谱逐列比较，用来回答
  "我改了参数/代码，结果到底变了没有"。

诚实的边界：清单记的是**文件名与路径**而不是数据内容的哈希 ——
底层谱文件被改过的话，验证不会发现（那是数据的问题，不是项目记录的问题）。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core.config import DRTConfig
from core.reporting import git_revision, environment_lines

MANIFEST_FILENAME = "Project_Manifest.json"
MANIFEST_SCHEMA_VERSION = 1
TOOL_NAME = "DRTexpress"


def _config_digest(config: DRTConfig) -> str:
    return hashlib.sha256(config.to_text().encode("utf-8")).hexdigest()[:16]


@dataclass
class ProjectManifest:
    schema_version: int
    config: DRTConfig
    input_paths: list
    counts: dict
    outputs: list
    created_utc: str = ""
    git_revision: str = ""
    environment: list = field(default_factory=list)
    config_digest: str = ""
    # 绘图/视图设置快照（色标范围、轴范围、标签、曲线样式…）——仅作复现记录，不参与验证
    view_settings: dict = field(default_factory=dict)

    @property
    def input_basename(self) -> list:
        return [os.path.basename(str(path)) for path in self.input_paths]


@dataclass
class VerifyReport:
    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    manifest: ProjectManifest = None

    def summary(self) -> str:
        head = "项目验证通过" if self.ok else "项目验证失败"
        lines = [f"{head}（错误 {len(self.errors)}，警告 {len(self.warnings)}）"]
        lines += [f"  ✗ {message}" for message in self.errors]
        lines += [f"  ! {message}" for message in self.warnings]
        return "\n".join(lines)


@dataclass
class RerunPlan:
    out_dir: str
    config: DRTConfig
    inputs: list
    missing_inputs: list = field(default_factory=list)


@dataclass
class ComparisonReport:
    common_files: list
    only_in_first: list
    only_in_second: list
    max_relative_difference: dict = field(default_factory=dict)
    differing_rows: dict = field(default_factory=dict)
    identical: bool = True
    tolerance: float = 1e-9

    def summary(self) -> str:
        if self.identical:
            return (f"两个项目一致（共同谱 {len(self.common_files)} 个，"
                    f"仅左 {len(self.only_in_first)}，仅右 {len(self.only_in_second)}）")
        parts = [f"两个项目**不一致**（共同谱 {len(self.common_files)} 个）"]
        for column, difference in sorted(self.max_relative_difference.items()):
            if difference > self.tolerance:
                parts.append(f"  · {column}: 最大相对差 {difference:.3g}"
                             f"（{self.differing_rows.get(column, 0)} 行）")
        if self.only_in_first:
            parts.append(f"  · 仅左项目有: {', '.join(self.only_in_first[:5])}")
        if self.only_in_second:
            parts.append(f"  · 仅右项目有: {', '.join(self.only_in_second[:5])}")
        return "\n".join(parts)


# --------------------------------------------------------------------- 写
def write_manifest(out_dir, config: DRTConfig, inputs, summary_path=None,
                   ok_count: int = 0, skipped=None, curve_paths=None,
                   view_settings=None) -> str:
    """写项目清单（GUI 批量与 CLI 都调用它）。返回清单路径。"""
    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    outputs = []
    if summary_path and os.path.isfile(str(summary_path)):
        outputs.append(os.path.basename(str(summary_path)))
    for path in list(curve_paths or []):
        if path:
            outputs.append(os.path.basename(str(path)))

    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_revision": git_revision(),
        "environment": environment_lines(),
        "config_digest": _config_digest(config),
        "config_text": config.to_text(),
        "input_paths": [str(path) for path in list(inputs or [])],
        "counts": {"ok": int(ok_count), "skipped": len(list(skipped or []))},
        "outputs": outputs,
        "view_settings": dict(view_settings or {}),
    }
    path = os.path.join(out_dir, MANIFEST_FILENAME)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path


def load_manifest(out_dir) -> ProjectManifest:
    path = os.path.join(str(out_dir), MANIFEST_FILENAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"该目录没有 {MANIFEST_FILENAME}（不是项目目录，或来自更早的版本）")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except Exception as exc:
        raise ValueError(f"项目清单无法解析（{type(exc).__name__}: {exc}）") from exc
    if not isinstance(raw, dict):
        raise ValueError("项目清单格式不对（顶层不是对象）")

    try:
        config = DRTConfig.from_text(str(raw.get("config_text", "")))
    except Exception as exc:
        raise ValueError(f"项目清单里的配置无法读回：{exc}") from exc

    view_settings = raw.get("view_settings", {}) or {}
    if not isinstance(view_settings, dict):
        view_settings = {}
    return ProjectManifest(
        schema_version=int(raw.get("schema_version", 0)),
        config=config,
        input_paths=list(raw.get("input_paths", []) or []),
        counts=dict(raw.get("counts", {}) or {}),
        outputs=list(raw.get("outputs", []) or []),
        created_utc=str(raw.get("created_utc", "")),
        git_revision=str(raw.get("git_revision", "")),
        environment=list(raw.get("environment", []) or []),
        config_digest=str(raw.get("config_digest", "")),
        view_settings=dict(view_settings),
    )


# --------------------------------------------------------------------- 验
def verify_project(out_dir, config: DRTConfig = None) -> VerifyReport:
    """检查项目目录是否自洽、是否与给定参数一致。"""
    errors, warnings = [], []
    try:
        manifest = load_manifest(out_dir)
    except FileNotFoundError as exc:
        return VerifyReport(ok=False, errors=[str(exc)])
    except ValueError as exc:
        return VerifyReport(ok=False, errors=[str(exc)])

    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        errors.append(f"清单版本不兼容（记录 {manifest.schema_version}，"
                      f"当前支持 {MANIFEST_SCHEMA_VERSION}）")

    missing = [name for name in manifest.outputs
               if not os.path.isfile(os.path.join(str(out_dir), str(name)))]
    if missing:
        errors.append(f"产物缺失 {len(missing)} 个: {', '.join(missing[:5])}")

    if config is not None and _config_digest(config) != manifest.config_digest:
        errors.append("参数与项目记录不同（当前参数 ≠ 生成该项目时的参数）")

    current_revision = git_revision()
    if manifest.git_revision and manifest.git_revision != current_revision:
        warnings.append(f"git 提交已变化（项目记录 {manifest.git_revision}，当前 {current_revision}）"
                        "：结果可能不同")

    return VerifyReport(ok=not errors, errors=errors, warnings=warnings, manifest=manifest)


# --------------------------------------------------------------------- 重跑
def plan_rerun(out_dir) -> RerunPlan:
    """拿回当初的配置与输入文件，供一键重跑。"""
    manifest = load_manifest(out_dir)
    missing = [os.path.basename(str(path)) for path in manifest.input_paths
               if not os.path.isfile(str(path))]
    return RerunPlan(out_dir=str(out_dir), config=manifest.config,
                     inputs=[str(path) for path in manifest.input_paths],
                     missing_inputs=missing)


# --------------------------------------------------------------------- 对比
def _load_summary(out_dir):
    path = os.path.join(str(out_dir), "Batch_DRT_Summary_Report.xlsx")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{out_dir} 里没有汇总表，无法对比")
    return pd.read_excel(path, sheet_name="DRT_Summary")


def compare_projects(first_dir, second_dir, tolerance: float = 1e-9) -> ComparisonReport:
    """逐谱逐列对比两个项目（只比较两边都有的谱与都是数值的列）。"""
    left, right = _load_summary(first_dir), _load_summary(second_dir)
    for frame in (left, right):
        if "Filename" not in frame.columns:
            raise ValueError("汇总表缺少 Filename 列，无法对比")

    left_names = [str(name) for name in left["Filename"]]
    right_names = [str(name) for name in right["Filename"]]
    common = sorted(set(left_names) & set(right_names))
    report = ComparisonReport(
        common_files=common,
        only_in_first=sorted(set(left_names) - set(right_names)),
        only_in_second=sorted(set(right_names) - set(left_names)),
        tolerance=float(tolerance),
    )

    left_indexed = left.set_index(left["Filename"].astype(str)).loc[common]
    right_indexed = right.set_index(right["Filename"].astype(str)).loc[common]

    for column in left_indexed.columns:
        if column not in right_indexed.columns:
            continue
        one = pd.to_numeric(left_indexed[column], errors="coerce")
        other = pd.to_numeric(right_indexed[column], errors="coerce")
        if one.isna().all() or other.isna().all():
            continue                                   # 非数值列（Stage 等）不参与差异度量
        difference = (one - other).abs()
        scale = pd.concat([one.abs(), other.abs()], axis=1).max(axis=1).replace(0, np.nan)
        relative = (difference / scale).fillna(difference)
        report.max_relative_difference[column] = float(relative.max())
        report.differing_rows[column] = int((relative > tolerance).sum())

    report.identical = (
        not report.only_in_first and not report.only_in_second
        and all(value <= tolerance for value in report.max_relative_difference.values())
    )
    return report
