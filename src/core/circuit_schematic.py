# src/core/circuit_schematic.py
"""把 circuit_dsl 的串并联电路画成两端口原理图（matplotlib，不依赖 Qt）。

布局是递归的：
* Series：子块从左到右排列、导线相连；
* Parallel：子块上下堆叠，左右各一条竖向母线（母线与子块端口用水平导线相连）；
* Element：画电阻锯齿、电容极板、电感线圈、CPE/W/Ws/Wo 方框，并在上方标元件 tag。

因此任意 Series/Parallel 嵌套都按同一套块几何绘制。输出可用于界面中的电路图控件、
HTML 报告中的内嵌图；`draw_circuit` 返回 matplotlib Figure，`circuit_schematic_png`
返回 PNG 字节，`circuit_schematic_base64` 返回纯 base64 字符串。
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Callable

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Rectangle

from core.circuit_dsl import CircuitNode, Element, Parallel, Series

WIRE_COLOR = "#1f2937"
TEXT_COLOR = "#111827"
KIND_TEXT = {"R": "R", "C": "C", "L": "L", "Q": "CPE", "W": "W", "Ws": "Ws", "Wo": "Wo"}
ELEMENT_WIDTH = {
    "R": 1.08, "C": 0.72, "L": 0.86, "Q": 0.88, "W": 0.86, "Ws": 0.98, "Wo": 0.98,
}


@dataclass
class _Block:
    width: float
    height: float
    draw: Callable     # draw(ax, cx, cy) 在中心 (cx,cy) 处绘制


def _wire(ax, x_values, y_values, *, width=1.45):
    ax.plot(x_values, y_values, color=WIRE_COLOR, linewidth=width,
            solid_capstyle="round", solid_joinstyle="round", zorder=2)


def _text(ax, x, y, text, *, size=10):
    ax.text(x, y, text, ha="center", va="bottom", fontsize=size,
            color=TEXT_COLOR, zorder=5)


def _element_block(element: Element) -> _Block:
    kind = element.kind
    tag = element.tag
    width = ELEMENT_WIDTH[kind]
    height = 0.98
    half = width / 2.0
    half_h = height / 2.0

    def draw(ax, cx, cy):
        _text(ax, cx, cy + 0.24, tag, size=10)
        if kind == "R":
            inner = 0.35
            points = [(-half, 0.0), (-inner, 0.0), (-inner + 0.025, 0.0)]
            zig = [(-inner, 0.0), (-inner * 0.82, 0.13), (-inner * 0.52, -0.13),
                   (-inner * 0.28, 0.13), (-inner * 0.02, -0.13),
                   (inner * 0.25, 0.13), (inner * 0.52, -0.13),
                   (inner * 0.78, 0.13), (inner, 0.0), (half, 0.0)]
            xs = [cx + x for x, _y in zig]
            ys = [cy + y for _x, y in zig]
            _wire(ax, xs, ys)
        elif kind == "C":
            gap = 0.065
            plate_h = 0.24
            _wire(ax, [cx - half, cx - gap], [cy, cy])
            _wire(ax, [cx + gap, cx + half], [cy, cy])
            _wire(ax, [cx - gap, cx - gap], [cy - plate_h, cy + plate_h], width=2.0)
            _wire(ax, [cx + gap, cx + gap], [cy - plate_h, cy + plate_h], width=2.0)
        elif kind == "L":
            coil_inner = 0.23
            _wire(ax, [cx - half, cx - coil_inner], [cy, cy])
            _wire(ax, [cx + coil_inner, cx + half], [cy, cy])
            count = 4
            loop_w = 2.0 * coil_inner / count
            for index in range(count):
                center_x = cx - coil_inner + (index + 0.5) * loop_w
                ax.add_patch(Arc((center_x, cy), loop_w, 0.24,
                                 theta1=0.0, theta2=180.0, color=WIRE_COLOR,
                                 linewidth=1.45, zorder=2))
        elif kind == "Q":
            box_w, box_h = 0.46, 0.30
            _wire(ax, [cx - half, cx - box_w / 2], [cy, cy])
            _wire(ax, [cx + box_w / 2, cx + half], [cy, cy])
            ax.add_patch(Rectangle((cx - box_w / 2, cy - box_h / 2), box_w, box_h,
                                   facecolor="white", edgecolor=WIRE_COLOR,
                                   linewidth=1.25, zorder=3))
            ax.text(cx, cy, "CPE", ha="center", va="center", fontsize=8,
                    color=TEXT_COLOR, zorder=4)
        elif kind in ("W", "Ws", "Wo"):
            box_w = 0.40 if kind == "W" else 0.48
            box_h = 0.32
            _wire(ax, [cx - half, cx - box_w / 2], [cy, cy])
            _wire(ax, [cx + box_w / 2, cx + half], [cy, cy])
            ax.add_patch(Rectangle((cx - box_w / 2, cy - box_h / 2), box_w, box_h,
                                   facecolor="white", edgecolor=WIRE_COLOR,
                                   linewidth=1.25, zorder=3))
            ax.text(cx, cy, KIND_TEXT[kind], ha="center", va="center",
                    fontsize=9 if kind == "W" else 8, color=TEXT_COLOR, zorder=4)
        else:  # pragma: no cover - DSL 已阻止未知 kind
            raise ValueError(f"未知元件类型: {kind!r}")

    return _Block(width, height, draw)


def _layout(circuit: CircuitNode) -> _Block:
    if isinstance(circuit, Element):
        return _element_block(circuit)
    children = [_layout(child) for child in circuit.children]
    if isinstance(circuit, Series):
        gap = 0.34
        total_width = sum(child.width for child in children) + gap * (len(children) - 1)
        total_height = max(child.height for child in children)

        def draw_series(ax, cx, cy):
            cursor = cx - total_width / 2.0
            for index, child in enumerate(children):
                child.draw(ax, cursor + child.width / 2.0, cy)
                if index + 1 < len(children):
                    right = cursor + child.width
                    _wire(ax, [right, right + gap], [cy, cy])
                cursor += child.width + gap

        return _Block(total_width, total_height, draw_series)
    if isinstance(circuit, Parallel):
        gap = 0.32
        bus_margin = 0.18
        total_width = max(child.width for child in children) + 2.0 * bus_margin
        total_height = sum(child.height for child in children) + gap * (len(children) - 1)
        top = total_height / 2.0
        centers = []
        for child in children:
            centers.append(top - child.height / 2.0)
            top -= child.height + gap

        def draw_parallel(ax, cx, cy):
            left_bus = cx - total_width / 2.0
            right_bus = cx + total_width / 2.0
            top_y = cy + max(centers)
            bottom_y = cy + min(centers)
            _wire(ax, [left_bus, left_bus], [bottom_y, top_y])
            _wire(ax, [right_bus, right_bus], [bottom_y, top_y])
            for child, center in zip(children, centers):
                child_cy = cy + center
                child.draw(ax, cx, child_cy)
                _wire(ax, [left_bus, cx - child.width / 2.0], [child_cy, child_cy])
                _wire(ax, [cx + child.width / 2.0, right_bus], [child_cy, child_cy])

        return _Block(total_width, total_height, draw_parallel)
    raise TypeError(f"未知电路节点: {type(circuit).__name__}")


def draw_circuit(circuit: CircuitNode) -> Figure:
    """画出电路 Figure（轴关闭、等比例）；用于界面显示、测试和导出。"""
    block = _layout(circuit)
    fig_width = float(np.clip(block.width * 0.86 + 0.9, 4.2, 16.0))
    fig_height = float(np.clip(block.height * 0.86 + 0.9, 1.8, 10.0))
    figure = Figure(figsize=(fig_width, fig_height), dpi=100)
    ax = figure.add_subplot(111)
    block.draw(ax, 0.0, 0.0)
    ax.set_xlim(-block.width / 2.0 - 0.32, block.width / 2.0 + 0.32)
    ax.set_ylim(-block.height / 2.0 - 0.22, block.height / 2.0 + 0.24)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    figure.tight_layout(pad=0.35)
    return figure


def circuit_schematic_png(circuit: CircuitNode, *, dpi: int = 140) -> bytes:
    """电路原理图 PNG 字节（供 Qt QPixmap / HTML data URI）。"""
    figure = draw_circuit(circuit)
    canvas = FigureCanvasAgg(figure)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight",
                   facecolor="white")
    canvas.draw()
    return buffer.getvalue()


def circuit_schematic_base64(circuit: CircuitNode, *, dpi: int = 120) -> str:
    """纯 base64（不含 data URI 前缀），供 HTML 报告嵌入。"""
    return base64.b64encode(circuit_schematic_png(circuit, dpi=dpi)).decode("ascii")
