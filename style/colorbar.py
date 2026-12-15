# style/colorbar.py
"""颜色条（colorbar）外观：平头无箭头、手动刻度间隔、刻度长度/粗细、标签字号与字体。

放在 `style/` 里理由同其它样式模块：逻辑可单测，界面只负责把控件值传进来。

"平头"指的是**不画两端的三角箭头**（matplotlib 的 `extend`）：
用户要的是像参考图那样两端齐平的色条，而不是带尖头的。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

_LOGGER = logging.getLogger(__name__)

MAX_TICKS = 60          # 手动间隔算出来的刻度上限，超了就退回自动，避免糊成一片


@dataclass(frozen=True)
class ColorbarStyle:
    """颜色条的外观设置（全部可选，缺省即 matplotlib 默认行为）。"""

    flat_ends: bool = False        # True = 不显示两端箭头
    tick_step: float = 0.0         # >0 时按该间隔手动布刻度；0 = 自动
    tick_length: float = 3.5
    tick_width: float = 0.8
    # 刻度**数字**的字号 / 字体（与下面的轴标签是两件事，别混用）
    tick_font_size: Optional[float] = None
    tick_font_family: Optional[str] = None
    # 颜色条**轴标签**的字号 / 字体 / 内容 / 显隐
    label_size: float = 11.0
    label_family: str = "DejaVu Sans"
    label_text: Optional[str] = None     # None = 沿用调用方给的标签（如 Gamma_Ohm）
    label_visible: bool = True
    # 颜色条与图的**横向距离**（matplotlib 的 pad）以及色条宽度占比（fraction）。
    # 这两个是创建 colorbar 时的参数，改完必须重绘才生效。
    pad: float = 0.02
    fraction: float = 0.035
    # 刻度线方向：out（向外，默认）/ in（向内）/ none（不显示）
    tick_direction: str = "out"
    # 刻度线颜色；空字符串 = 沿用默认（黑）。**只作用于刻度线**，数字保持原色
    tick_color: str = ""
    # 颜色条的**纵向长短**：0 表示与主图等高；0.5 表示一半高度（matplotlib 的 shrink）
    shrink: float = 0.0

    def describe(self) -> str:
        parts = ["平头" if self.flat_ends else "尖头"]
        parts.append(f"间隔 {self.tick_step:g}" if self.tick_step > 0 else "间隔 自动")
        parts.append(f"{self.label_family} {self.label_size:g}pt")
        parts.append(f"间距 {self.pad:g}")
        parts.append("长度 与图等高" if self.shrink <= 0 else f"长度 {self.shrink:g}×")
        return "，".join(parts)


def tick_positions(vmin: float, vmax: float, step: float,
                   max_ticks: int = MAX_TICKS) -> Optional[List[float]]:
    """按固定间隔算刻度位置（例如 0, 50, 100 … 400）。

    * `step <= 0` → None（表示"自动"，调用方保持 matplotlib 默认刻度）；
    * 范围退化（vmax <= vmin）→ None；
    * 算出来超过 `max_ticks` 个 → None（间隔太小，交给自动更合理）。

    端点处理：**只保留间隔的整数倍**（严格等间隔），从"不小于 vmin 的第一个倍数"
    到"不超过 vmax 的最后一个"。不额外补 vmin/vmax 本身 —— 那会破坏等间隔
    （例如 12~47 间隔 10 只应是 20/30/40，而不是 12、20、30、40、47）。
    """
    low, high = float(vmin), float(vmax)
    if step is None or float(step) <= 0 or high <= low:
        return None

    step_value = float(step)
    start = np.ceil(low / step_value) * step_value
    stop = np.floor(high / step_value) * step_value
    if stop < start:
        return None

    count = int(round((stop - start) / step_value)) + 1
    if count > max_ticks or count <= 0:
        return None

    ticks = [float(start + index * step_value) for index in range(count)]
    # 浮点累积误差：抹到 step 的小数位，避免 0.30000000000000004 这种刻度
    decimals = max(0, -int(np.floor(np.log10(abs(step_value)))) + 3)
    return [round(value, decimals) for value in ticks]


def resolve_extend(extend: str, flat_ends: bool) -> str:
    """平头时把 extend 强制为 'neither'（不画箭头）；否则原样返回。"""
    if flat_ends:
        return "neither"
    return extend or "neither"


def apply_colorbar_style(colorbar, style: Optional[ColorbarStyle]) -> bool:
    """把外观应用到已创建的颜色条；返回是否生效。

    只做"创建之后仍可改"的部分：**箭头（extend）必须在创建时决定**，
    所以它由调用方在 `fig.colorbar(..., extend=resolve_extend(...))` 里传入。
    """
    if colorbar is None or style is None:
        return False

    ticks = None
    try:
        low, high = (float(value) for value in colorbar.ax.get_ylim())
        ticks = tick_positions(low, high, float(style.tick_step or 0.0))
    except Exception:
        ticks = None
    if ticks:
        try:
            colorbar.set_ticks(ticks)
        except Exception as exc:        # noqa: BLE001 - 刻度数非法时 matplotlib 会拒绝
            _LOGGER.debug("set_ticks(%s) 失败：%s", ticks, exc)

    length = max(0.0, float(style.tick_length))
    width = max(0.1, float(style.tick_width))
    # 刻度数字用 tick_font_size；没给就沿用 label_size（老行为）
    tick_size = max(1.0, float(style.tick_font_size or style.label_size))
    size = max(1.0, float(style.label_size))
    # 刻度数字的字体：独立于标签字体（没给才回落到标签字体，兼容旧调用）
    tick_family = style.tick_font_family or style.label_family
    # 刻度方向：matplotlib 没有 "不显示" 这个 direction，用 length=0 表达
    direction = (style.tick_direction or "out").strip().lower()
    if direction not in ("out", "in", "none"):
        direction = "out"
    length_eff = 0.0 if direction == "none" else length
    tick_kwargs = dict(length=length_eff, width=width, labelsize=tick_size,
                       direction="out" if direction == "none" else direction)
    try:
        colorbar.ax.tick_params(labelfontfamily=tick_family, **tick_kwargs)
    except Exception:
        # 老版本 matplotlib 不支持 labelfontfamily，退回只设几何
        colorbar.ax.tick_params(**tick_kwargs)

    # 刻度线：**只改线**，不动数字（用户明确要求数字保持原本颜色）。
    #
    # 两个坑（都实测踩过）：
    # 1) 直接 `line.set_color()` 会被 `Colorbar.update_ticks()` 在绘制时重建刻度而冲掉，
    #    必须走 `tick_params(color=...)`（它写进 `_major_tick_kw`，重建后仍生效）；
    # 2) `tick_params(color=...)` 会连**数字**一起染色，所以随后要把 labelcolor 还原成
    #    变化前的颜色，保证"只改线"。
    if style.tick_color:
        label_colour = "black"
        try:
            major = colorbar.ax.yaxis.get_major_ticks()
            if major:
                label_colour = major[0].label1.get_color()
        except Exception as exc:        # noqa: BLE001 - 取不到就用默认黑
            _LOGGER.debug("读取刻度数字颜色失败：%s", exc)
        try:
            colorbar.ax.tick_params(axis="both", which="both", color=style.tick_color)
            colorbar.ax.tick_params(axis="both", which="both", labelcolor=label_colour)
        except Exception as exc:        # noqa: BLE001 - 老版本 matplotlib 可能不支持
            _LOGGER.debug("刻度颜色设置失败：%s", exc)

    # 提到色块之上：`direction='in'` 时刻度画在色条内部，zorder 低于 QuadMesh 会被盖住
    for axis in (colorbar.ax.yaxis, colorbar.ax.xaxis):
        for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
            for line in (getattr(tick, "tick1line", None),
                         getattr(tick, "tick2line", None)):
                if line is not None:
                    line.set_zorder(10.0)

    # 标签：内容可手填（支持 $…$ 上下标），字号/显隐独立控制
    if style.label_text is not None:
        try:
            colorbar.set_label(style.label_text)
        except Exception as exc:        # noqa: BLE001 - 直接写 label 文本兜底
            _LOGGER.debug("set_label 失败：%s", exc)
    label = colorbar.ax.yaxis.label
    label.set_visible(bool(style.label_visible))
    label.set_fontsize(size)
    try:
        label.set_fontfamily(style.label_family)
    except Exception as exc:            # noqa: BLE001 - 字体不存在时 matplotlib 会忽略
        _LOGGER.debug("颜色条标签 set_fontfamily 失败：%s", exc)
    try:
        colorbar.outline.set_linewidth(width)
    except Exception as exc:            # noqa: BLE001 - outline 缺失不影响主体
        _LOGGER.debug("颜色条 outline 设置失败：%s", exc)
    return True
