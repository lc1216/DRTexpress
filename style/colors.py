# style/colors.py
"""颜色与色标：色阶目录、颜色解析、色标范围钳制、超出范围的颜色。

设计目标（按用户要求）：

1. **默认钳制**：色标范围取 [vmin, vmax]，**高于 vmax 的值用 vmax 处的颜色，
   低于 vmin 的值用 vmin 处的颜色** —— 也就是"超出范围就用边界颜色"，
   而不是被丢掉或者把色标撑大。
2. **可手动设定**：vmin/vmax 可显式给出；不给则按数据自动。
3. **超出范围的颜色可自定义**：用取色器或 RGB/HEX 文本指定 `under` / `over`；
   不指定时 `under` = 色阶首色、`over` = 色阶末色（这正是"用边界颜色"的含义）。

本模块**不依赖 Qt**，便于单元测试；界面侧只负责把文本/取色器结果传进来。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

# 色阶目录（原来写死在 modules/drt_batch.py 里，现在集中到这里）
COLORMAP_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("Coolwarm (冷暖红蓝渐变)", "coolwarm"),
    ("Jet (经典彩虹色)", "jet"),
    ("Rainbow (多彩霓虹色)", "rainbow"),
    ("Seismic (极化深演红蓝)", "seismic"),
    ("Viridis (高对比学术翠绿)", "viridis"),
    ("Plasma (炫光极光黄紫)", "plasma"),
    ("Inferno (暗夜炽热熔岩)", "inferno"),
    ("Spectral (对称光谱蓝绿红)", "Spectral"),
    ("RdYlBu (经典红黄深蓝)", "RdYlBu"),
    ("Ocean (深海渐变)", "ocean"),
)
DEFAULT_COLORMAP = "coolwarm"


def colormap_keys() -> list:
    return [key for _, key in COLORMAP_CHOICES]


# ------------------------------------------------------------------ 颜色解析
def parse_color(text: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    """把用户输入的文本解析成 RGBA（0~1）。无法解析返回 None。

    支持：
    * `#RGB` / `#RRGGBB` / `#RRGGBBAA`
    * `R,G,B` 或 `R,G,B,A`（0~255 整数，或 0~1 小数；两者都接受）
    * matplotlib 颜色名（`red`、`steelblue` …）
    * 空/None → None（表示"用色阶自身的边界颜色"）
    """
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None

    if raw.startswith("#"):
        try:
            return mcolors.to_rgba(raw)
        except ValueError:
            return None

    if "," in raw:
        parts = [item.strip() for item in raw.split(",")]
        if len(parts) not in (3, 4):
            return None
        try:
            values = [float(item) for item in parts]
        except ValueError:
            return None
        if any(value < 0 for value in values):
            return None
        # 全是 0~1 视为归一化，否则按 0~255 处理
        if all(value <= 1.0 for value in values):
            rgba = values
        else:
            if any(value > 255 for value in values):
                return None
            rgba = [value / 255.0 for value in values]
        if len(rgba) == 3:
            rgba.append(1.0)
        return tuple(float(channel) for channel in rgba)

    try:
        return mcolors.to_rgba(raw)
    except ValueError:
        return None


def format_color(rgba: Optional[Sequence[float]]) -> str:
    """RGBA(0~1) → `#RRGGBB`（忽略 alpha）；None → 空字符串。"""
    if rgba is None:
        return ""
    return mcolors.to_hex(tuple(float(channel) for channel in rgba[:3]))


# ------------------------------------------------------------------ 范围解析
def resolve_range(values, vmin: Optional[float] = None, vmax: Optional[float] = None
                  ) -> Tuple[float, float]:
    """决定色标范围：显式给的值优先，其余按数据的有限值自动取。

    * vmin > vmax 时自动交换（并保持"小值在下限"的直觉）；
    * 全是 NaN/inf 时退回 (0, 1)，避免 matplotlib 报错。
    """
    array = np.asarray(values, dtype=float).ravel()
    finite = array[np.isfinite(array)]
    low = float(np.min(finite)) if finite.size else 0.0
    high = float(np.max(finite)) if finite.size else 1.0
    if high <= low:
        high = low + 1.0

    resolved_min = low if vmin is None else float(vmin)
    resolved_max = high if vmax is None else float(vmax)
    if resolved_max < resolved_min:
        resolved_min, resolved_max = resolved_max, resolved_min
    if resolved_max == resolved_min:
        resolved_max = resolved_min + 1.0
    return resolved_min, resolved_max


# ------------------------------------------------------- 色阶 + 超出范围颜色
def build_cmap(key: str = DEFAULT_COLORMAP,
               under: Optional[str] = None,
               over: Optional[str] = None):
    """取色阶，并把"超出范围的颜色"设好。

    `under`/`over` 不给时，默认取色阶自身的首/末色 —— 这样"高于上限用上限颜色、
    低于下限用下限颜色"，也就是用户要的默认钳制行为。
    """
    base = plt.get_cmap(key or DEFAULT_COLORMAP)
    cmap = base.copy()

    under_rgba = parse_color(under)
    over_rgba = parse_color(over)
    if under_rgba is None:
        under_rgba = base(0.0)
    if over_rgba is None:
        over_rgba = base(1.0)
    cmap.set_under(under_rgba)
    cmap.set_over(over_rgba)
    return cmap


@dataclass(frozen=True)
class ColorLimits:
    """一次绘图的色标配置：范围、色阶（含 under/over）、colorbar 的 extend。"""

    vmin: float
    vmax: float
    cmap: object
    extend: str          # 'neither' / 'min' / 'max' / 'both'
    clamped_low: int     # 被压到下限的样本数
    clamped_high: int    # 被压到上限的样本数

    def describe(self) -> str:
        return (f"color {self.vmin:g} ~ {self.vmax:g}"
                f"（低于下限 {self.clamped_low} 点、高于上限 {self.clamped_high} 点按边界颜色）")


def color_limits(values, colormap: str = DEFAULT_COLORMAP,
                 vmin: Optional[float] = None, vmax: Optional[float] = None,
                 under: Optional[str] = None, over: Optional[str] = None,
                 extend: Optional[str] = None) -> ColorLimits:
    """一次算好色标所需的一切（范围、色阶、extend、越界点数）。

    `extend`：None 时自动判断 —— 只有**自定义**了 under/over 才加箭头
    （默认钳制不画箭头，因为边界颜色本来就是色阶自身的首末色）。
    """
    array = np.asarray(values, dtype=float).ravel()
    finite = array[np.isfinite(array)]
    low, high = resolve_range(finite, vmin, vmax)

    clamped_low = int(np.sum(finite < low))
    clamped_high = int(np.sum(finite > high))

    if extend is None:
        custom = parse_color(under) is not None or parse_color(over) is not None
        extend = "both" if custom else "neither"
    if extend not in ("neither", "min", "max", "both"):
        raise ValueError(f"extend 只能是 neither/min/max/both，收到 {extend!r}")

    return ColorLimits(
        vmin=low, vmax=high, cmap=build_cmap(colormap, under, over),
        extend=extend, clamped_low=clamped_low, clamped_high=clamped_high,
    )
