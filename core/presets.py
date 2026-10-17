# core/presets.py
"""参数预设：把一套分析参数存成可复用的名字。

* **内置预设**是"合理的起点"，不是经过标定的推荐值 —— 每个都带一句说明适用场景；
* **用户预设**存在用户目录（`%APPDATA%/DRTexpress/presets.json`，可用参数覆盖路径），
  JSON 里直接放既有配置序列化的文本，所以**不发明新格式**，也天然带 Schema_Version 校验；
* 同名时**用户预设覆盖内置预设**（用户总该能改掉我们给的默认）；
* 存储文件损坏或含旧版本条目时**跳过并记录原因**（`last_error`），不让整个预设列表消失。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from core.config import DRTConfig

APP_DIR_NAME = "DRTexpress"
STORE_FILENAME = "presets.json"


@dataclass
class Preset:
    name: str
    config: DRTConfig
    description: str = ""
    builtin: bool = False


def default_store_path() -> str:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, APP_DIR_NAME, STORE_FILENAME)


def builtin_presets() -> list:
    """内置预设：常见场景的**起点**（不是标定过的推荐参数）。"""
    return [
        Preset(
            name="锂电-常规 (Standard DRT)",
            description="锂电/超级电容常见谱：离散网格 + GCV 选 λ，开 L0、关 C0；"
                        "先用它看全貌，再按需要加强平滑或换基函数。",
            config=DRTConfig(
                mode="Standard DRT", framework="Discrete Regularization",
                data_used="Combined Re-Im Data", reg_kernel="Standard L2",
                density=60, use_L0=True, use_C0=False, use_gcv=True,
                f_min=0.01, f_max=1e5,      # 面板可表达的频段（也是这类谱的常见范围）
                ci_method="Bayesian Covariance", noise_model="Gaussian",
            ),
            builtin=True,
        ),
        Preset(
            name="高阻/固态-稳健 (Robust)",
            description="低频容易有坏点（接触、漂移）的体系：Huber 稳健加权 + 基函数框架 + "
                        "开启 L0/C0 吸收寄生效应。先看 Lin-KK 是否通过。",
            config=DRTConfig(
                mode="Standard DRT", framework="Basis Functions", basis_type="Gaussian",
                rbf_val=2.0, density=50, use_L0=True, use_C0=True, use_gcv=True,
                f_min=0.01, f_max=1e5,
                noise_model="Huber (robust)", huber_k=1.345,
                ci_method="Bayesian Covariance",
            ),
            builtin=True,
        ),
        Preset(
            name="投稿-严格不确定度 (Publication)",
            description="要报区间与峰归属时用：λ 边缘化可信区间（把 λ 的不确定性算进去）+ "
                        "ZARC 物理核 + BIC 自动选峰数。较慢，但结论更经得起审稿。",
            config=DRTConfig(
                mode="Standard DRT", framework="Basis Functions", basis_type="Gaussian",
                rbf_val=2.0, density=60, use_L0=True, use_C0=True, use_gcv=True,
                f_min=0.01, f_max=1e5,
                ci_method="Marginalized Lambda (Evidence)",
                # 启用分峰就必须给峰位初值（配置层的刻意校验）：BIC 会在这些初值上选峰数
                peak_deconv_enabled=True, peak_tau_positions=(1e-3, 1e-2, 1e-1),
                peak_model="ZARC (Cole-Cole)",
                peak_n_selection="Auto (BIC)", noise_model="Gaussian",
            ),
            builtin=True,
        ),
    ]


class PresetStore:
    """预设仓库：内置 + 用户（用户同名覆盖内置），落在 JSON 文件里。"""

    def __init__(self, path=None):
        self.path = str(path) if path else default_store_path()
        self.last_error = ""

    # ------------------------------------------------------------- 读
    def _load_user_entries(self) -> dict:
        self.last_error = ""
        if not os.path.isfile(self.path):
            return {}
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except Exception as exc:
            self.last_error = f"预设文件无法读取（{type(exc).__name__}: {exc}）"
            return {}
        if not isinstance(raw, dict):
            self.last_error = "预设文件格式不对（顶层不是对象）"
            return {}

        entries, problems = {}, []
        for name, payload in raw.items():
            if not isinstance(payload, dict) or "text" not in payload:
                problems.append(f"{name}: 条目缺少配置文本")
                continue
            try:
                config = DRTConfig.from_text(str(payload["text"]))
            except Exception as exc:
                problems.append(f"{name}: {exc}")
                continue
            entries[str(name)] = Preset(
                name=str(name), config=config,
                description=str(payload.get("description", "")), builtin=False,
            )
        if problems:
            self.last_error = "部分预设被跳过：" + "；".join(problems[:3])
        return entries

    def list(self) -> list:
        """内置 + 用户；同名时用户覆盖内置。"""
        merged = {preset.name: preset for preset in builtin_presets()}
        merged.update(self._load_user_entries())
        return sorted(merged.values(), key=lambda preset: preset.name)

    def get(self, name: str) -> Preset:
        for preset in self.list():
            if preset.name == name:
                return preset
        raise KeyError(f"找不到预设 {name!r}（可用 drtcli presets 列出全部）")

    # ------------------------------------------------------------- 写
    def save(self, name: str, config: DRTConfig, description: str = "") -> Preset:
        name = str(name).strip()
        if not name:
            raise ValueError("预设名不能为空")
        raw = {}
        if os.path.isfile(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    raw = loaded
            except Exception:
                raw = {}          # 坏文件：以本次写入为准（并保留 last_error 提示）
        raw[name] = {"description": str(description), "text": config.to_text()}

        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(raw, handle, ensure_ascii=False, indent=2)
        return Preset(name=name, config=config, description=str(description), builtin=False)

    def delete(self, name: str) -> bool:
        """只删用户预设；内置预设返回 False（不能被删掉）。"""
        if not os.path.isfile(self.path):
            return False
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except Exception:
            return False
        if not isinstance(raw, dict) or name not in raw:
            return False
        raw.pop(name)
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(raw, handle, ensure_ascii=False, indent=2)
        return True
