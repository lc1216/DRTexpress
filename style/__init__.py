# style/__init__.py
"""绘图样式包：颜色/色标与曲线样式的集中实现（不依赖 Qt，可单独测试）。

* `style.colors`：色阶目录、颜色解析（HEX / RGB / 名称）、
  **色标范围钳制**（超出范围用边界颜色）与"超出范围的颜色"自定义；
* `style.curves`：线宽/透明度/标记点样式，以及按序列取色。

界面模块（`modules/*`）只负责把控件值传进来，不在这里塞 Qt 代码。
"""

from style.axes import AxisLimits, apply_axis_limits, resolve_axis_pair
from style.colors import (
    COLORMAP_CHOICES,
    DEFAULT_COLORMAP,
    ColorLimits,
    build_cmap,
    color_limits,
    colormap_keys,
    format_color,
    parse_color,
    resolve_range,
)
from style.curves import (
    CURVE_STYLES,
    CurveStyle,
    apply_curve_style,
    sample_curve,
    sequence_colors,
)

__all__ = [
    "AxisLimits",
    "apply_axis_limits",
    "resolve_axis_pair",
    "COLORMAP_CHOICES",
    "DEFAULT_COLORMAP",
    "ColorLimits",
    "build_cmap",
    "color_limits",
    "colormap_keys",
    "format_color",
    "parse_color",
    "resolve_range",
    "CURVE_STYLES",
    "CurveStyle",
    "apply_curve_style",
    "sample_curve",
    "sequence_colors",
]
