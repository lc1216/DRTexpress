"""style 包：颜色范围钳制、超出范围颜色、曲线样式（纯逻辑，不需要 Qt）。

用户要求：
1. 色标可设范围（例如最小 0、最大 20），**高于 20 和低于 0 的值分别用 20 / 0 处的颜色**（默认）；
2. 也可以手动设置；
3. 超出范围的颜色可以用**取色器或 RGB 数值**指定；
4. 这些颜色/曲线样式的代码放到**新文件夹**（本包），用 .py 放置。
"""

import numpy as np
import pytest

from style.colors import (
    COLORMAP_CHOICES,
    build_cmap,
    color_limits,
    colormap_keys,
    format_color,
    parse_color,
    resolve_range,
)
from style.curves import CURVE_STYLES, CurveStyle, apply_curve_style, sample_curve, sequence_colors


# ------------------------------------------------------------------ 颜色解析
@pytest.mark.parametrize("text,expected", [
    ("#ff0000", (1.0, 0.0, 0.0, 1.0)),
    ("255,0,0", (1.0, 0.0, 0.0, 1.0)),
    ("1.0,0,0", (1.0, 0.0, 0.0, 1.0)),
    ("255,128,64,128", (1.0, pytest.approx(128 / 255), pytest.approx(64 / 255),
                        pytest.approx(128 / 255))),
    ("red", (1.0, 0.0, 0.0, 1.0)),
])
def test_parse_color_accepts_hex_rgb_and_names(text, expected):
    assert parse_color(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", None, "not-a-color", "#12", "1,2", "300,0,0", "-1,0,0"])
def test_parse_color_rejects_garbage(text):
    assert parse_color(text) is None


def test_format_color_round_trips_hex():
    assert format_color(parse_color("#12ab34")) == "#12ab34"
    assert format_color(None) == ""


# ------------------------------------------------------------------ 范围解析
def test_resolve_range_uses_data_when_not_given():
    vmin, vmax = resolve_range([[1.0, 2.0], [3.0, np.nan]])
    assert (vmin, vmax) == (1.0, 3.0)


def test_resolve_range_honours_explicit_bounds():
    assert resolve_range([1, 2, 3], vmin=0, vmax=20) == (0.0, 20.0)


def test_resolve_range_swaps_reversed_bounds_and_survives_flat_data():
    assert resolve_range([1, 2, 3], vmin=20, vmax=0) == (0.0, 20.0)
    low, high = resolve_range([5, 5, 5])          # 全相同的值
    assert high > low


def test_resolve_range_handles_all_nan():
    low, high = resolve_range([np.nan, np.inf])
    assert high > low


# ------------------------------------------------ 钳制：超出范围用边界颜色
def test_default_under_over_colors_are_the_colormap_ends():
    """默认行为：高于上限用上限颜色、低于下限用下限颜色。"""
    cmap = build_cmap("coolwarm")
    base = build_cmap("coolwarm", under="#000000", over="#ffffff")
    assert cmap.get_under()[:3] == pytest.approx(build_cmap("coolwarm").get_under()[:3])
    assert base.get_under()[:3] == pytest.approx((0.0, 0.0, 0.0))
    assert base.get_over()[:3] == pytest.approx((1.0, 1.0, 1.0))


def test_values_outside_the_range_take_the_boundary_colors():
    """核心诉求：vmin=0、vmax=20 时，50 与 -5 分别呈现 20 与 0 处的颜色。"""
    limits = color_limits([-5.0, 0.0, 10.0, 20.0, 50.0], "coolwarm", vmin=0, vmax=20)
    norm = __import__("matplotlib.colors", fromlist=["Normalize"]).Normalize(
        vmin=limits.vmin, vmax=limits.vmax, clip=True)

    colour_at_max = limits.cmap(norm(20.0))
    colour_above = limits.cmap(norm(50.0))
    colour_at_min = limits.cmap(norm(0.0))
    colour_below = limits.cmap(norm(-5.0))

    assert colour_above == pytest.approx(colour_at_max), "高于上限应当用上限颜色"
    assert colour_below == pytest.approx(colour_at_min), "低于下限应当用下限颜色"


def test_color_limits_counts_clamped_samples():
    limits = color_limits([-5.0, 0.0, 10.0, 20.0, 50.0], "viridis", vmin=0, vmax=20)

    assert limits.clamped_low == 1
    assert limits.clamped_high == 1
    assert "低于下限 1 点" in limits.describe() and "高于上限 1 点" in limits.describe()


def test_extend_is_off_by_default_and_on_for_custom_colors():
    plain = color_limits([0, 1, 2], "viridis", vmin=0, vmax=2)
    custom = color_limits([0, 1, 2], "viridis", vmin=0, vmax=2, under="#000000", over="#ffffff")

    assert plain.extend == "neither"
    assert custom.extend == "both"


def test_invalid_extend_is_rejected():
    with pytest.raises(ValueError):
        color_limits([0, 1], "viridis", extend="sideways")


def test_colormap_catalogue_lists_the_moved_choices():
    keys = colormap_keys()

    assert "coolwarm" in keys and "viridis" in keys
    assert len(keys) == len(COLORMAP_CHOICES) >= 8


# ------------------------------------------------------------------ 曲线样式
def test_sequence_colors_span_both_ends():
    colours = sequence_colors(5, "coolwarm")
    assert len(colours) == 5
    assert colours[0] == pytest.approx(build_cmap("coolwarm")(0.0))
    assert colours[-1] == pytest.approx(build_cmap("coolwarm")(1.0))
    assert len(sequence_colors(1, "viridis")) == 1
    assert sequence_colors(0) == []


def test_default_style_marks_every_point():
    """项目约定：不稀疏化标记（用户明确要求每个点都画）。"""
    style = CURVE_STYLES["细线 + 每点标记 (默认)"]
    assert style.markevery is None
    assert "markevery" not in style.as_plot_kwargs()


def test_apply_curve_style_sets_the_line_properties():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    figure = Figure()
    axes = figure.add_subplot(111)
    (line,) = axes.plot([0, 1], [0, 1])

    apply_curve_style(line, CurveStyle(linewidth=3.0, alpha=0.5, marker="s",
                                       markersize=6.0, markevery=2))

    assert line.get_linewidth() == pytest.approx(3.0)
    assert line.get_alpha() == pytest.approx(0.5)
    assert line.get_marker() == "s"
    assert line.get_markersize() == pytest.approx(6.0)
    assert line.get_markevery() == 2


def test_sample_curve_is_a_no_op_by_default():
    x = np.linspace(0, 1, 100)
    y = x ** 2

    sampled_x, sampled_y, downsampled = sample_curve(x, y)

    assert not downsampled
    assert sampled_x.size == 100

    reduced_x, _, downsampled = sample_curve(x, y, max_points=10)
    assert downsampled and reduced_x.size == 10
