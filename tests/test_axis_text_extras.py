"""刻度长度、标签显隐、电压边沿标签偏移（Axis 弹窗新增控件）。

用户要求：
1. 可以控制刻度的**长短**（X/Y 分别控制，与粗细一致）；
2. 图片里的几个**标签**（标题 / 横轴标签 / 纵轴标签）可以控制**是否显示**；
3. 纵轴**上边沿与下边沿**的电压标签可以**上下移动**，且**分别控制**。

逻辑在 `style/axes.py`（`TextStyle` / `apply_text_and_frame` / `folded_tick_positions`）。

注意：本文件里的 CSV 用 `chr(10)` 拼行 —— 之前几次用反斜杠 n 写在补丁脚本里，
被解释成真换行，把字符串字面量截断了（写补丁时踩过两次）。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch
from style.axes import TextStyle, apply_text_and_frame, folded_tick_positions


def _axes():
    from matplotlib.figure import Figure

    axes = Figure().add_subplot(111)
    axes.set_title("title")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    return axes


# ------------------------------------------------- 刻度长度 / 标签显隐
def test_tick_lengths_are_independent_per_axis():
    axes = _axes()

    apply_text_and_frame(axes, TextStyle(tick_length_x=9.0, tick_length_y=2.0))

    assert axes.xaxis.get_major_ticks()[0].tick1line.get_markersize() == pytest.approx(9.0)
    assert axes.yaxis.get_major_ticks()[0].tick1line.get_markersize() == pytest.approx(2.0)


def test_zero_tick_length_is_allowed():
    """长度 0 合法（刻度缩进去只剩边框），不像粗细那样被夹到 0.1。"""
    axes = _axes()

    apply_text_and_frame(axes, TextStyle(tick_length_x=0.0))

    assert axes.xaxis.get_major_ticks()[0].tick1line.get_markersize() == pytest.approx(0.0)


def test_labels_can_be_hidden_individually():
    axes = _axes()

    apply_text_and_frame(axes, TextStyle(show_title=False, show_x_label=True,
                                         show_y_label=False))

    assert axes.title.get_visible() is False
    assert axes.xaxis.label.get_visible() is True
    assert axes.yaxis.label.get_visible() is False


# ------------------------------------------------- 电压边沿标签位置
def test_folded_tick_positions_default_three_points():
    assert folded_tick_positions(9) == pytest.approx([0.0, 4.0, 8.0])
    assert folded_tick_positions(5) == pytest.approx([0.0, 2.0, 4.0])


def test_folded_tick_positions_shift_each_edge_independently():
    positions = folded_tick_positions(9, bottom_shift=1.0, top_shift=2.0)

    assert positions == pytest.approx([1.0, 4.0, 6.0])
    assert positions[0] > 0.0, "下边沿标签应当上移"
    assert positions[-1] < 8.0, "上边沿标签应当下移"


def test_folded_tick_positions_stay_distinct_even_with_huge_shifts():
    """踩过的坑：偏移过大时三点重合 -> matplotlib 报 FixedLocator 数量不匹配。"""
    positions = folded_tick_positions(5, bottom_shift=99.0, top_shift=99.0)

    assert len(positions) == 3
    assert positions[0] < positions[1] < positions[2]
    assert all(0.0 <= value <= 4.0 for value in positions)


def test_folded_tick_positions_edge_sizes():
    assert folded_tick_positions(1) == [0.0]
    assert len(folded_tick_positions(2)) == 3


# ------------------------------------------------- 界面接线
def _drt_dir(tmp_workdir, count=5):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-4, 2, 30)
    for index in range(count):
        gamma = 25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
        rows = ["Tau_s,Gamma_Ohm"] + [f"{t:.6g},{v:.6g}" for t, v in zip(tau, gamma)]
        (work / f"EIS-p-{index + 1}_drt.csv").write_text(chr(10).join(rows) + chr(10),
                                                         encoding="utf-8")
    return work


def _map_module(tmp_workdir):
    work = _drt_dir(tmp_workdir)
    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "2D Map" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    return module


def test_new_controls_exist_with_defaults(qapp):
    module = ModDrtBatch()

    for name in ("spin_tick_len_x", "spin_tick_len_y", "cb_show_title",
                 "cb_show_xlabel", "cb_show_ylabel",
                 "spin_top_label_shift", "spin_bottom_label_shift"):
        assert hasattr(module, name), name

    assert module.spin_tick_len_x.value() == pytest.approx(3.5)
    assert module.spin_tick_len_y.value() == pytest.approx(3.5)
    assert (module.cb_show_title.isChecked() and module.cb_show_xlabel.isChecked()
            and module.cb_show_ylabel.isChecked())
    assert module.spin_top_label_shift.value() == pytest.approx(0.0)
    assert module.spin_bottom_label_shift.value() == pytest.approx(0.0)


def test_rendering_applies_lengths_and_visibility(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module.spin_tick_len_x.setValue(10.0)
    module.spin_tick_len_y.setValue(5.0)
    module.cb_show_title.setChecked(False)
    module.cb_show_ylabel.setChecked(False)

    module._render_current_view()

    assert module.ax.title.get_visible() is False
    assert module.ax.yaxis.label.get_visible() is False
    assert module.ax.xaxis.label.get_visible() is True
    assert module.ax.xaxis.get_major_ticks()[0].tick1line.get_markersize() == pytest.approx(10.0)
    assert module.ax.yaxis.get_major_ticks()[0].tick1line.get_markersize() == pytest.approx(5.0)


def test_voltage_edge_labels_can_be_moved(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module.cb_axis_voltage.setChecked(True)
    module.spin_bottom_label_shift.setValue(0.5)
    module.spin_top_label_shift.setValue(0.5)

    module._render_current_view()

    positions = list(module.ax.get_yticks())
    labels = [text.get_text() for text in module.ax.get_yticklabels()]
    assert len(positions) == 3 and len(labels) == 3, (positions, labels)
    assert positions[0] > 0.0 and positions[-1] < 4.0, positions
    assert labels == ["1.5", "4.3", "1.5"], labels


# ------------------------------------------------ 纵轴刻度线方向 + 标签加粗
@pytest.mark.parametrize("index,expected_dir,zero_length", [
    (0, "out", False),
    (1, "in", False),
    (2, "out", True),
])
def test_y_tick_direction_has_three_states(qapp, tmp_workdir, index, expected_dir,
                                           zero_length):
    module = _map_module(tmp_workdir)
    module.dd_y_tick_dir.setCurrentIndex(index)

    module._render_current_view()

    tick = module.ax.yaxis.get_major_ticks()[0]
    assert tick._tickdir == expected_dir
    if zero_length:
        assert tick.tick1line.get_markersize() == pytest.approx(0.0)
    else:
        assert tick.tick1line.get_markersize() > 0


@pytest.mark.parametrize("x_bold,y_bold", [(True, True), (False, True),
                                           (True, False), (False, False)])
def test_x_and_y_labels_have_independent_bold_switches(qapp, tmp_workdir,
                                                       x_bold, y_bold):
    module = _map_module(tmp_workdir)
    module.cb_x_label_bold.setChecked(x_bold)
    module.cb_y_label_bold.setChecked(y_bold)

    module._render_current_view()

    assert module.ax.xaxis.label.get_fontweight() == ("bold" if x_bold else "normal")
    assert module.ax.yaxis.label.get_fontweight() == ("bold" if y_bold else "normal")


def test_label_bold_defaults_to_bold(qapp):
    module = ModDrtBatch()
    assert module.cb_x_label_bold.isChecked() is True
    assert module.cb_y_label_bold.isChecked() is True
