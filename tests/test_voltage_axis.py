"""电压轴（初→末→初）与 Axis 弹窗的三处调整。

用户要求：
1. `Ratio (H:W)` 两个控件移入 Axis Range 弹窗；
2. 删除 Axis 弹窗里"Y 按 log10"的勾选框；
3. Axis 弹窗内可按 **电压初 - 电压末 - 电压初** 设置纵轴，默认 1.5V - 4.3V - 1.5V。

`voltage_profile` 的纯逻辑在 `style/axes.py`，这里既测逻辑也测界面接线。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch
from style.axes import voltage_axis_limits, voltage_profile


def _has_ancestor(widget, ancestor) -> bool:
    cursor = widget
    while cursor is not None:
        if cursor is ancestor:
            return True
        cursor = cursor.parentWidget()
    return False


def _drt_dir(tmp_workdir, count=8):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 40)
    for index in range(count):
        gamma = 25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
        with open(work / f"EIS-p-{index + 1}_drt.csv", "w", encoding="utf-8") as handle:
            handle.write("Tau_s,Gamma_Ohm\n")
            for t, value in zip(tau, gamma):
                handle.write(f"{t:.6g},{value:.6g}\n")
    return work


def _map_module(tmp_workdir):
    work = _drt_dir(tmp_workdir)
    module = ModDrtBatch()
    module.resize(1300, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "2D Map" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    return module


# ---------------------------------------------------------- 纯逻辑：电压扫描
def test_voltage_profile_is_a_triangle_sweep():
    profile = voltage_profile(5)

    assert profile.tolist() == pytest.approx([1.5, 2.9, 4.3, 2.9, 1.5])
    assert profile[0] == pytest.approx(1.5) and profile[-1] == pytest.approx(1.5)
    assert profile.max() == pytest.approx(4.3)


def test_voltage_profile_defaults_and_custom_back_value():
    default = voltage_profile(10)
    assert default.min() == pytest.approx(1.5) and default.max() == pytest.approx(4.3)
    rising = default[: len(default) // 2 + 1]
    assert np.all(np.diff(rising) > 0), "前半段应当单调上升"
    falling = default[len(default) // 2:]
    assert np.all(np.diff(falling) <= 0), "后半段应当单调下降"

    custom = voltage_profile(6, 1.5, 4.3, 2.0)
    assert custom[0] == pytest.approx(1.5) and custom[-1] == pytest.approx(2.0)


def test_voltage_profile_edge_sizes():
    assert voltage_profile(0).size == 0
    assert voltage_profile(1).tolist() == pytest.approx([1.5])
    assert voltage_profile(2).tolist() == pytest.approx([1.5, 4.3])


def test_voltage_axis_limits_covers_the_sweep():
    low, high = voltage_axis_limits(voltage_profile(9))

    assert low == pytest.approx(1.5) and high == pytest.approx(4.3)
    assert voltage_axis_limits(np.array([])) == (0.0, 1.0)


# ------------------------------------------------------------ 界面：三处调整
def test_ratio_controls_moved_into_the_frame_dialog(qapp):
    module = ModDrtBatch()

    for name in ("spin_aspect_h", "spin_aspect_w"):
        assert _has_ancestor(getattr(module, name), module._ratio_dialog), \
            f"{name} 应当移入 Frame & Ratio 弹窗"
        assert not _has_ancestor(getattr(module, name), module._plot_settings_dialog)


def test_y_log10_control_is_removed(qapp):
    module = ModDrtBatch()

    assert not hasattr(module, "cb_axis_y_log10"), "Y 按 log10 的控件应当删除"
    assert hasattr(module, "cb_axis_x_log10"), "X 按 log10 保留"


def test_voltage_controls_exist_with_the_requested_defaults(qapp):
    module = ModDrtBatch()

    for name in ("cb_axis_voltage", "spin_v_start", "spin_v_end", "spin_v_back"):
        assert hasattr(module, name), name
    assert module.cb_axis_voltage.isChecked() is False, "默认不启用电压轴"
    assert module.spin_v_start.value() == pytest.approx(1.5)
    assert module.spin_v_end.value() == pytest.approx(4.3)
    assert module.spin_v_back.value() == pytest.approx(1.5)


def test_voltage_mode_gives_a_folded_axis_with_voltage_ticks(qapp, tmp_workdir):
    """折叠轴：纵轴坐标是**位置**，刻度标签才是电压。

    用户的要求是"纵轴下边沿 1.5V、中间 4.3V、上边沿 1.5V"——
    因为同一电位（1.5V）在序列首尾各出现一次，坐标不能用电压本身（那样 4.3 只能在顶端）。
    """
    module = _map_module(tmp_workdir)
    module.cb_axis_voltage.setChecked(True)

    module._render_current_view()

    assert module.ax.get_ylabel() == "Potential (V)"
    labels = [text.get_text() for text in module.ax.get_yticklabels()]
    assert labels, "应当有电压刻度标签"
    # 用户要求：只显示电压下限与上限（中间电压不显示）—— 因此恰好三处刻度
    assert len(labels) == 3, labels
    assert labels[0] == "1.5", labels          # 下边沿
    assert labels[1] == "4.3", labels          # 中间折返点
    assert labels[-1] == "1.5", labels         # 上边沿
    assert labels.index("4.3") == len(labels) // 2, labels

    module._refresh_axis_button()
    assert "1.5" in module.btn_axis_range.text() and "4.3" in module.btn_axis_range.text()


def test_manual_y_range_is_ignored_on_the_folded_axis(qapp, tmp_workdir):
    """折叠轴的纵轴单位是"位置"，手动 Y 范围（如 0~55）套上去会误导 —— X 仍生效。"""
    module = _map_module(tmp_workdir)
    module.cb_axis_voltage.setChecked(True)
    module.cb_axis_manual.setChecked(True)
    module.spin_axis_x_min.setValue(-4.0)
    module.spin_axis_x_max.setValue(1.0)
    module.spin_axis_y_min.setValue(0.0)
    module.spin_axis_y_max.setValue(55.0)

    module._render_current_view()

    x_low, x_high = module.ax.get_xlim()
    assert x_low == pytest.approx(1e-4, rel=1e-6) and x_high == pytest.approx(1e1, rel=1e-6)
    y_low, y_high = module.ax.get_ylim()
    assert y_high < 20, f"折叠轴不应套用手动 Y 范围（拿到 {y_low}~{y_high}）"


def test_voltage_mode_is_independent_of_the_manual_range_switch(qapp, tmp_workdir):
    """踩过的坑：第一版把电压设置塞进 `_axis_limits()`，自动模式下它返回 None，
    于是勾了"纵轴用电压"也毫无反应。"""
    module = _map_module(tmp_workdir)
    module.cb_axis_manual.setChecked(False)
    module.cb_axis_voltage.setChecked(True)

    module._render_current_view()

    assert module.ax.get_ylabel() == "Potential (V)"


def test_step_index_axis_is_used_when_voltage_mode_is_off(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module.cb_axis_voltage.setChecked(False)

    module._render_current_view()

    assert "Step Index" in module.ax.get_ylabel()


# ------------------------------------------------- 山脉图（Ridge Plot）
def _ridge_module(tmp_workdir):
    work = _drt_dir(tmp_workdir, count=9)
    module = ModDrtBatch()
    module.resize(1300, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "Ridge" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    return module


def test_ridge_plot_uses_cascade_label_without_voltage(qapp, tmp_workdir):
    """山脉图是"叠曲线 + 层偏移"，所以纵轴标签是 "γ + Cascade Offset"。"""
    module = _ridge_module(tmp_workdir)
    module.cb_axis_voltage.setChecked(False)

    module._render_current_view()

    assert "Cascade Offset" in module.ax.get_ylabel()


def test_ridge_voltage_ticks_span_the_axis(qapp, tmp_workdir):
    """回归：Ridge 分支里曾有一段重复代码用**行号**设刻度，

    覆盖了"行号 × 层间距"的换算，于是 1.5/4.3/1.5 三个标签全挤在轴底部。
    """
    module = _ridge_module(tmp_workdir)
    module.cb_axis_voltage.setChecked(True)

    module._render_current_view()

    labels = [text.get_text() for text in module.ax.get_yticklabels()]
    assert labels == ["1.5", "4.3", "1.5"], labels
    ticks = [float(value) for value in module.ax.get_yticks()]
    low, high = module.ax.get_ylim()
    span = high - low
    assert len(ticks) == 3
    assert ticks[1] - ticks[0] > 0.2 * span, f"刻度未铺开：{ticks}"
    assert ticks[2] - ticks[1] > 0.2 * span, f"刻度未铺开：{ticks}"


def test_ridge_plot_shows_potential_axis_when_voltage_is_on(qapp, tmp_workdir):
    """用户报告：山脉图勾了"纵轴用电压"后，标签和刻度数字都没跟着变。"""
    module = _ridge_module(tmp_workdir)
    module.cb_axis_voltage.setChecked(True)

    module._render_current_view()

    assert module.ax.get_ylabel() == "Potential (V)"
    labels = [text.get_text() for text in module.ax.get_yticklabels()]
    assert labels == ["1.5", "4.3", "1.5"], labels
    positions = [float(value) for value in module.ax.get_yticks()]
    assert len(positions) == 3
    assert positions[0] < positions[1] < positions[2]
    # 中间刻度应落在上下两端的中点（折叠轴）
    assert positions[1] == pytest.approx((positions[0] + positions[2]) / 2.0, rel=1e-6)
