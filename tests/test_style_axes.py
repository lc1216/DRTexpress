"""`style/axes.py`：坐标范围（含对数轴的 log10 输入约定）。

用户要求："增加控制横轴和纵轴刻度的控件，点击之后跳出窗口，设置横轴和纵轴的显示范围"。
范围换算与校验放在 `style/`（纯逻辑），界面只负责把控件值传进来。
"""

import numpy as np
import pytest

from style.axes import AxisLimits, apply_axis_limits, resolve_axis_pair


def _axes():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    return Figure().add_subplot(111)


# ------------------------------------------------------------- 单轴换算
def test_both_ends_required():
    assert resolve_axis_pair(None, 10, log10_scale=False) is None
    assert resolve_axis_pair(-5, None, log10_scale=True) is None


def test_linear_pairs_pass_through_and_swap_when_reversed():
    assert resolve_axis_pair(0, 55, log10_scale=False) == (0.0, 55.0)
    assert resolve_axis_pair(55, 0, log10_scale=False) == (0.0, 55.0)


def test_log10_input_is_converted_to_data_values():
    low, high = resolve_axis_pair(-6, 2, log10_scale=True)
    assert low == pytest.approx(1e-6)
    assert high == pytest.approx(1e2)


def test_log10_input_is_clipped_to_avoid_overflow():
    low, high = resolve_axis_pair(-500, 500, log10_scale=True)
    assert np.isfinite(low) and np.isfinite(high)
    assert high > low > 0


def test_equal_ends_are_rejected():
    with pytest.raises(ValueError):
        resolve_axis_pair(3, 3, log10_scale=False)


def test_non_positive_range_is_ignored_on_a_log_axis():
    """线性轴允许 0/负值（如 Y 0~30）；对数轴给非正值时 matplotlib 只警告并忽略。"""
    assert resolve_axis_pair(0, 30, log10_scale=False) == (0.0, 30.0)

    ax = _axes()
    ax.set_xscale("log")
    with pytest.warns(UserWarning):
        changed = apply_axis_limits(ax, AxisLimits(x_min=-1, x_max=1, log10_x=False))
    assert changed is False, "被忽略的范围不应报告为已生效"


# ------------------------------------------------------------------ 整体
def test_axis_limits_dataclass_reports_what_is_set():
    limits = AxisLimits(x_min=-5, x_max=2, log10_x=True)
    assert limits.has_x and not limits.has_y
    assert "X -5~2" in limits.describe() and "log10" in limits.describe()
    assert AxisLimits().describe() == "自动"


def test_apply_axis_limits_sets_linear_and_log_ranges():
    ax = _axes()
    ax.set_xscale("log")

    changed = apply_axis_limits(ax, AxisLimits(x_min=-4, x_max=1, y_min=0, y_max=30))

    assert changed
    assert ax.get_xlim() == pytest.approx((1e-4, 1e1), rel=1e-6)
    assert ax.get_ylim() == pytest.approx((0.0, 30.0))


def test_apply_axis_limits_is_a_no_op_without_limits():
    ax = _axes()
    ax.set_xlim(0, 10)

    assert not apply_axis_limits(ax, None)
    assert not apply_axis_limits(ax, AxisLimits(x_min=-5))       # 只有一端 -> 不生效
    assert ax.get_xlim() == pytest.approx((0.0, 10.0))
