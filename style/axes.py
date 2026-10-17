# style/axes.py
"""坐标轴显示范围：手动设 X/Y 的上下限（可对对数轴按 log10 输入）。

放在 `style/` 里而不是界面模块里，理由同 `colors.py`：逻辑可单测，界面只负责传值。

对数轴的约定（重要）：matplotlib 的 `set_xlim` 接受的是**数据值**（正数），
但用户面对 τ/f 这类跨越多个数量级的轴时习惯写 `-6 ~ 2`（表示 1e-6 ~ 1e2）。
因此这里显式区分两种输入：

* `log10_x=True`  → 输入是 log10 值，写回轴时换算成 `10**value`；
* `log10_x=False` → 输入就是数据值。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AxisLimits:
    """一次绘图的坐标范围设置。`None` 表示该轴不设限（自动）。"""

    x_min: Optional[float] = None
    x_max: Optional[float] = None
    y_min: Optional[float] = None
    y_max: Optional[float] = None
    log10_x: bool = True
    log10_y: bool = False

    @property
    def has_x(self) -> bool:
        return self.x_min is not None and self.x_max is not None

    @property
    def has_y(self) -> bool:
        return self.y_min is not None and self.y_max is not None

    def describe(self) -> str:
        parts = []
        if self.has_x:
            unit = "log10" if self.log10_x else "值"
            parts.append(f"X {self.x_min:g}~{self.x_max:g} ({unit})")
        if self.has_y:
            unit = "log10" if self.log10_y else "值"
            parts.append(f"Y {self.y_min:g}~{self.y_max:g} ({unit})")
        return "，".join(parts) if parts else "自动"


def resolve_axis_pair(low, high, *, log10_scale: bool) -> Optional[Tuple[float, float]]:
    """把一对输入换算成可以直接喂给 `set_xlim/set_ylim` 的 (low, high)。

    * 两个都给才生效（缺一个就返回 None，表示"该轴自动"）；
    * 高低颠倒时自动交换；
    * 对数输入做 `10**value` 换算，并要求结果为正、且 low < high。
    """
    if low is None or high is None:
        return None
    low, high = float(low), float(high)
    if low == high:
        raise ValueError(f"范围的两端不能相同：{low:g}")
    if low > high:
        low, high = high, low
    if log10_scale:
        # 限制在可表示的范围内，避免 10**400 之类的溢出
        low = float(np.clip(low, -300.0, 300.0))
        high = float(np.clip(high, -300.0, 300.0))
        low, high = 10.0 ** low, 10.0 ** high
    # 注意：**不**在这里做"必须为正"的检查 —— 线性轴允许 0/负值（例如 Y 范围 0~30）。
    # 对数轴传入非正值时由 matplotlib 自己报错（那是真的非法）。
    return low, high


def apply_axis_limits(ax, limits: Optional[AxisLimits]) -> bool:
    """把范围应用到坐标轴；返回是否真的改了。

    `limits=None` 或两端没给全 → 不动（保持自动）。
    对数轴若已被 matplotlib 设为 log，则 `10**value` 的结果正好是合法数据值。
    """
    if limits is None:
        return False
    changed = False

    pair_x = resolve_axis_pair(limits.x_min, limits.x_max, log10_scale=limits.log10_x)
    if pair_x is not None:
        try:
            ax.set_xlim(*pair_x)
        except Exception:
            pass
        # matplotlib 对"对数轴给非正值"只警告并忽略 —— 所以以**实际结果**为准
        changed = changed or bool(np.allclose(ax.get_xlim(), pair_x, rtol=1e-9, atol=0.0))

    pair_y = resolve_axis_pair(limits.y_min, limits.y_max, log10_scale=limits.log10_y)
    if pair_y is not None:
        try:
            ax.set_ylim(*pair_y)
        except Exception:
            pass
        changed = changed or bool(np.allclose(ax.get_ylim(), pair_y, rtol=1e-9, atol=0.0))

    return changed
