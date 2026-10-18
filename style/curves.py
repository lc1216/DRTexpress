# style/curves.py
"""曲线样式：线宽/透明度/标记点，以及"按序列取色"的辅助函数。

这些原本散在 `modules/drt_batch.py` 里（线宽、marker、`cmap(idx/(n-1))` 之类），
按用户要求统一挪到 `style/` 包，界面模块只负责把这些样式用到自己的曲线上。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from style.colors import DEFAULT_COLORMAP


# 标记形状：标签 -> (matplotlib marker, 是否"球体近似")
#
# "球体（近似）"用实心圆 + 更深的描边 + 半透明高光实现 —— matplotlib 的标记
# 不支持真正的渐变球面，这里明确是**近似**，不假装是三维球。
MARKER_CHOICES = (
    ("无标记", None),
    ("圆点", "o"),
    ("球体（近似）", "sphere"),
    ("方块", "s"),
    ("三角", "^"),
    ("菱形", "D"),
    ("叉", "x"),
    ("十字", "+"),
)


def resolve_marker(choice) -> Optional[str]:
    """把下拉里的标签（或直接给的 marker 字符）解析成 matplotlib marker。"""
    if choice is None:
        return None
    text = str(choice)
    for label, marker in MARKER_CHOICES:
        if text == label:
            return "o" if marker == "sphere" else marker
    return text or None


def is_sphere_marker(choice) -> bool:
    """是否用了"球体（近似）"（需要额外的描边/高光处理）。"""
    return str(choice or "") == "球体（近似）"


@dataclass(frozen=True)
class CurveStyle:
    """一条曲线的画法：**线与点分开控制**。

    * 线：`linewidth` / `linestyle` / `alpha`
    * 点：`marker` / `markersize` / `markeredgewidth`（球体近似会自动加描边）

    `markevery=None` 表示**每个点都画标记**（本项目默认不做稀疏化 —— 用户明确要求
    "每个点都要"，曾被 `markevery=点数//12` 误伤过）。
    """

    linewidth: float = 1.2
    linestyle: str = "-"
    alpha: float = 0.85
    marker: Optional[str] = "o"
    markersize: float = 2.4
    markeredgewidth: float = 0.0
    markevery: Optional[int] = None

    def as_plot_kwargs(self) -> dict:
        kwargs = {
            "linewidth": max(0.0, float(self.linewidth)),
            "linestyle": self.linestyle or "-",
            "alpha": float(np.clip(self.alpha, 0.05, 1.0)),
            # matplotlib 要求"无标记"用字符串 "None"；直接传 Python None 会抛
            # ValueError: Unrecognized marker style None（实测踩过）
            "marker": resolve_marker(self.marker) or "None",
            "markersize": max(0.0, float(self.markersize)),
        }
        edge = max(0.0, float(self.markeredgewidth))
        if is_sphere_marker(self.marker):
            # 球体近似：加深描边，让每个点看起来有"球"的轮廓
            kwargs["markeredgecolor"] = "#333333"
            kwargs["markeredgewidth"] = max(edge, 0.35)
        elif edge > 0:
            kwargs["markeredgewidth"] = edge
        if self.markevery:
            kwargs["markevery"] = int(self.markevery)
        return kwargs


# 预置几种常用样式（界面下拉用）
CURVE_STYLES = {
    "细线 + 每点标记 (默认)": CurveStyle(),
    "粗线 + 每点标记": CurveStyle(linewidth=2.0, markersize=3.2),
    "细线 + 稀疏标记": CurveStyle(linewidth=1.0, markersize=2.0, markevery=6),
    "纯线 (无标记)": CurveStyle(marker=None),
}


def sequence_colors(count: int, colormap: str = DEFAULT_COLORMAP) -> list:
    """按序列从色阶取 count 个颜色（首=色阶起点，末=色阶终点）。

    谱数很少时也保证首末取到两端，避免 1 条谱时取到 0.0/0 除零。
    """
    if count <= 0:
        return []
    cmap = plt.get_cmap(colormap or DEFAULT_COLORMAP)
    if count == 1:
        return [cmap(0.0)]
    return [cmap(index / (count - 1)) for index in range(count)]


def apply_curve_style(line, style: CurveStyle):
    """把样式应用到已画出的 Line2D（就地修改；线与点分别设置）。"""
    kwargs = style.as_plot_kwargs()
    line.set_linewidth(kwargs["linewidth"])
    line.set_linestyle(kwargs["linestyle"])
    line.set_alpha(kwargs["alpha"])
    line.set_marker(kwargs["marker"])
    line.set_markersize(kwargs["markersize"])
    if "markeredgewidth" in kwargs:
        line.set_markeredgewidth(kwargs["markeredgewidth"])
    if "markeredgecolor" in kwargs:
        line.set_markeredgecolor(kwargs["markeredgecolor"])
    if style.markevery:
        line.set_markevery(int(style.markevery))
    return line


def sample_curve(x, y, max_points: Optional[int] = None):
    """可选的下采样（**默认不采样**：project 约定"每个点都要"）。

    仅在显式给 `max_points` 且点数超过它时才做等间距抽取，并返回一个布尔标记，
    调用方可以据此在图上注明"已抽样"。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not max_points or x.size <= max_points:
        return x, y, False
    index = np.linspace(0, x.size - 1, int(max_points)).astype(int)
    return x[index], y[index], True
