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


@dataclass(frozen=True)
class CurveStyle:
    """一条曲线的画法。

    `markevery=None` 表示**每个点都画标记**（本项目默认不做稀疏化 —— 用户明确要求
    "每个点都要"，曾被 `markevery=点数//12` 误伤过）。
    """

    linewidth: float = 1.2
    alpha: float = 0.85
    marker: Optional[str] = "o"
    markersize: float = 2.4
    markevery: Optional[int] = None

    def as_plot_kwargs(self) -> dict:
        kwargs = {
            "linewidth": self.linewidth,
            "alpha": self.alpha,
            "marker": self.marker,
            "markersize": self.markersize,
        }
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
    """把样式应用到已画出的 Line2D（就地修改）。"""
    line.set_linewidth(style.linewidth)
    line.set_alpha(style.alpha)
    line.set_marker(style.marker if style.marker else "None")
    line.set_markersize(style.markersize)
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
