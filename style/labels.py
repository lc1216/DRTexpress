# style/labels.py
"""轴标签 / 颜色条标签：内容（支持 mathtext 上下标）+ 字号 + 显隐。

放在 `style/` 里理由同其它样式模块：逻辑可单测，界面只负责传值。

上下标用 matplotlib 的 mathtext：`$H_2O$`、`$x^{2}$`、`$\\tau$ (s)`。
这里只做**轻量校验**（`$` 是否成对），真正的解析交给 matplotlib ——
`$` 不成对时 matplotlib 会抛异常并让整张图变空，所以值得提前拦一下。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

_LOGGER = logging.getLogger(__name__)

INK_DEFAULT = 11.0


@dataclass(frozen=True)
class LabelSpec:
    """一条标签的设置。

    `text=None` 表示"不覆盖"—— 沿用渲染时自动生成的标签（例如 `Tau_s`）。
    空字符串则视为"清空"（画面上没有文字），与 None 区分开。
    """

    text: Optional[str] = None
    size: Optional[float] = None
    visible: bool = True
    family: Optional[str] = None

    def describe(self) -> str:
        body = "自动" if self.text is None else (self.text or "（空）")
        size = "默认" if self.size is None else f"{self.size:g}pt"
        family = "" if not self.family else f" · {self.family}"
        return f"{body} · {size}{family}" + ("" if self.visible else " · 隐藏")


def validate_mathtext(text: Optional[str]) -> Tuple[bool, str]:
    """检查 `$` 是否成对（mathtext 的最小必要检查）。

    返回 `(ok, message)`；`ok=False` 时调用方应提示用户而不是直接去画 ——
    matplotlib 遇到不成对的 `$` 会抛 ValueError，整张图会失败。
    """
    if not text:
        return True, ""
    if text.count("$") % 2 != 0:
        return False, "数学文本的 $ 必须成对出现（例如 $H_2O$）"
    # 成对但内部为空（$$）会让 mathtext 报错
    parts = text.split("$")
    for index in range(1, len(parts), 2):
        if not parts[index].strip():
            return False, "空的 $…$ 无法解析，请写入具体公式"
    return True, ""


def apply_axis_label(ax, which: str, spec: Optional[LabelSpec]) -> bool:
    """把标签设置应用到 x / y 轴；返回是否生效。"""
    if ax is None or spec is None:
        return False
    which = str(which).lower()
    if which not in ("x", "y"):
        raise ValueError(f"which 只能是 x 或 y，收到 {which!r}")

    axis = ax.xaxis if which == "x" else ax.yaxis
    label = axis.label
    label.set_visible(bool(spec.visible))
    if spec.text is not None:
        # 不成对的 $ 由 matplotlib 自行按字面渲染（实测不会崩），
        # 这里只如实写入；`validate_mathtext` 的结果留给调用方做提示用。
        label.set_text(spec.text)
    if spec.size is not None:
        label.set_fontsize(max(1.0, float(spec.size)))
    if spec.family:
        try:
            label.set_fontfamily(spec.family)
        except Exception as exc:        # noqa: BLE001 - 字体不存在时 matplotlib 会忽略
            _LOGGER.debug("set_fontfamily(%s) 失败：%s", spec.family, exc)
    return True


def apply_colorbar_label(colorbar, spec: Optional[LabelSpec]) -> bool:
    """把标签设置应用到颜色条（`cbar.set_label` + 字号/显隐）。"""
    if colorbar is None or spec is None:
        return False
    axis = getattr(colorbar, "ax", None)
    if axis is None:
        return False
    label = axis.yaxis.label
    label.set_visible(bool(spec.visible))
    if spec.text is not None:
        try:
            colorbar.set_label(spec.text)
        except Exception:
            axis.yaxis.label.set_text(spec.text)
        label = axis.yaxis.label
        label.set_visible(bool(spec.visible))
    if spec.size is not None:
        label.set_fontsize(max(1.0, float(spec.size)))
    if spec.family:
        # 与 apply_axis_label 保持一致：颜色条标签同样支持独立字体
        try:
            label.set_fontfamily(spec.family)
        except Exception as exc:        # noqa: BLE001 - 字体不存在时 matplotlib 会忽略
            _LOGGER.debug("颜色条 set_fontfamily(%s) 失败：%s", spec.family, exc)
    return True
