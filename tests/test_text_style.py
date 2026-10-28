"""字体（种类+大小）、X/Y 刻度粗细（分别控制）、边框粗细。

用户要求：这些都放在 Axis Range 弹窗里。
逻辑在 `style/axes.py`（`TextStyle` / `apply_text_and_frame`），界面只负责传值。
"""

import matplotlib
import pytest

matplotlib.use("Agg")

from matplotlib.figure import Figure

from modules.drt_batch import ModDrtBatch
from style.axes import (
    FONT_FAMILIES,
    TextStyle,
    apply_text_and_frame,
    available_font_families,
    resolve_font,
)


def _axes():
    axes = Figure().add_subplot(111)
    axes.set_title("title")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    return axes


# ---------------------------------------------------------------- 纯逻辑
def test_text_style_describes_itself():
    text = TextStyle(family="Arial", size=12, tick_width_x=1.5, tick_width_y=2.0,
                     spine_width=2.5).describe()
    assert "Arial" in text and "12" in text and "1.5" in text and "2.5" in text


def test_available_fonts_are_listed_and_unknown_falls_back():
    usable = available_font_families()
    assert usable, "至少要有一个可用字体"
    assert "DejaVu Sans" in usable
    assert resolve_font("NoSuchFont-xyz") == "DejaVu Sans"
    assert resolve_font(None) == "DejaVu Sans"


def test_apply_sets_title_labels_and_spines():
    axes = _axes()

    changed = apply_text_and_frame(axes, TextStyle(family="DejaVu Sans", size=15.0,
                                                   tick_width_x=2.0, tick_width_y=3.0,
                                                   spine_width=4.0))

    assert changed
    assert axes.title.get_fontsize() == pytest.approx(15.0)
    assert axes.xaxis.label.get_fontsize() == pytest.approx(15.0)
    assert axes.yaxis.label.get_fontsize() == pytest.approx(15.0)
    assert axes.spines["left"].get_linewidth() == pytest.approx(4.0)
    assert axes.spines["bottom"].get_linewidth() == pytest.approx(4.0)


def test_x_and_y_tick_widths_are_independent():
    """用户要求 X / Y 分别控制刻度粗细。"""
    axes = _axes()

    apply_text_and_frame(axes, TextStyle(tick_width_x=1.0, tick_width_y=3.0))

    x_tick = axes.xaxis.get_major_ticks()[0]
    y_tick = axes.yaxis.get_major_ticks()[0]
    assert x_tick.tick1line.get_markeredgewidth() == pytest.approx(1.0)
    assert y_tick.tick1line.get_markeredgewidth() == pytest.approx(3.0)


def test_degenerate_values_are_clamped():
    axes = _axes()

    apply_text_and_frame(axes, TextStyle(size=0.0, tick_width_x=0.0,
                                         tick_width_y=-2.0, spine_width=0.0))

    assert axes.title.get_fontsize() >= 1.0
    assert axes.spines["left"].get_linewidth() >= 0.1
    assert axes.yaxis.get_major_ticks()[0].tick1line.get_markeredgewidth() >= 0.1


def test_apply_is_a_no_op_without_a_style():
    assert apply_text_and_frame(_axes(), None) is False


def test_font_family_catalogue_mentions_chinese_fonts():
    assert any("YaHei" in name or "Hei" in name for name in FONT_FAMILIES)


# ---------------------------------------------------------------- 界面接线
def test_axis_dialog_has_the_three_control_groups(qapp):
    module = ModDrtBatch()

    for name in ("dd_font_family", "spin_font_size",
                 "spin_tick_width_x", "spin_tick_width_y", "spin_spine_width"):
        assert hasattr(module, name), name

    assert module.dd_font_family.count() >= 1, "字体下拉应当有候选项"
    assert module.spin_font_size.value() == pytest.approx(11.0)
    assert module.spin_tick_width_x.value() == pytest.approx(0.8)
    assert module.spin_tick_width_y.value() == pytest.approx(0.8)
    assert module.spin_spine_width.value() == pytest.approx(1.0)

    # 拆窗后：字体/边框在 Frame & Ratio，刻度粗细分别在 X / Y 弹窗
    dialogs = (module._x_axis_dialog, module._y_axis_dialog, module._ratio_dialog)
    for name in ("dd_font_family", "spin_font_size", "spin_tick_width_x",
                 "spin_tick_width_y", "spin_spine_width"):
        parent = getattr(module, name).parentWidget()
        assert parent in dialogs, f"{name} 应当在某个轴控制窗里"


def test_axis_dialog_layout_has_no_overlapping_cells(qapp):
    """上次的教训：控件叠在同一格会让它点不到。这里把重叠当失败条件。"""
    module = ModDrtBatch()
    layout = module._axis_dialog.layout()

    occupied = {}
    duplicates = []
    for index in range(layout.count()):
        row, column, _, _ = layout.getItemPosition(index)
        if (row, column) in occupied:
            duplicates.append((row, column))
        occupied[(row, column)] = index
    assert not duplicates, f"这些格子叠了多个控件: {duplicates}"


def test_rendering_applies_the_text_style(qapp, tmp_workdir):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = __import__("numpy").logspace(-4, 2, 30)
    for index in range(4):
        gamma = 25.0 * __import__("numpy").exp(
            -0.5 * ((__import__("numpy").log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
        with open(work / f"EIS-p-{index + 1}_drt.csv", "w", encoding="utf-8") as handle:
            handle.write("Tau_s,Gamma_Ohm\n")
            for t, value in zip(tau, gamma):
                handle.write(f"{t:.6g},{value:.6g}\n")

    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "2D Map" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    module.spin_font_size.setValue(16.0)
    module.spin_tick_width_x.setValue(2.0)
    module.spin_tick_width_y.setValue(3.0)
    module.spin_spine_width.setValue(4.0)

    module._render_current_view()

    assert module.ax.title.get_fontsize() == pytest.approx(16.0)
    assert module.ax.spines["left"].get_linewidth() == pytest.approx(4.0)
    assert module.ax.xaxis.get_major_ticks()[0].tick1line.get_markeredgewidth() == pytest.approx(2.0)
    assert module.ax.yaxis.get_major_ticks()[0].tick1line.get_markeredgewidth() == pytest.approx(3.0)
