"""曲线控制弹窗：迁入 Render Style / 纵向偏移 / Curve Style，线与点分开控制。

用户要求：
1. 新建一个"曲线控制"控件，点击弹出窗口；
2. 把 `纵向等间隔偏移`、`Curve Style`、`Render Style` 都移进去；
3. 增加线宽控制；
4. **线与点分开控制**；
5. 可以控制标记点是"三维球"还是别的形状（本项目用**球体近似**：
   实心圆 + 深色描边；matplotlib 不支持真正的渐变球面，这点在代码里写明）。
"""

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog

from modules.drt_batch import ModDrtBatch
from style.curves import MARKER_CHOICES, CurveStyle, apply_curve_style, is_sphere_marker, resolve_marker


def _has_ancestor(widget, ancestor) -> bool:
    cursor = widget
    while cursor is not None:
        if cursor is ancestor:
            return True
        cursor = cursor.parentWidget()
    return False


# ---------------------------------------------------------------- 纯逻辑
def test_marker_choices_include_a_sphere_approximation():
    labels = [label for label, _ in MARKER_CHOICES]

    assert "球体（二维近似）" in labels, labels
    assert resolve_marker("球体（二维近似）") == "o"
    assert is_sphere_marker("球体（二维近似）") is True
    assert is_sphere_marker("方块") is False


def test_sphere_style_adds_a_dark_edge():
    kwargs = CurveStyle(marker="球体（二维近似）", markersize=8.0).as_plot_kwargs()

    assert kwargs["marker"] == "o"
    assert kwargs["markeredgecolor"] == "#333333"
    assert kwargs["markeredgewidth"] >= 0.35


def test_line_and_marker_attributes_are_independent():
    style = CurveStyle(linewidth=4.0, linestyle="--", markersize=9.0, marker="s",
                       markeredgewidth=2.0)

    kwargs = style.as_plot_kwargs()

    assert kwargs["linewidth"] == pytest.approx(4.0)
    assert kwargs["linestyle"] == "--"
    assert kwargs["markersize"] == pytest.approx(9.0)
    assert kwargs["marker"] == "s"
    assert kwargs["markeredgewidth"] == pytest.approx(2.0)


def test_apply_curve_style_sets_linestyle_and_edges():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    (line,) = Figure().add_subplot(111).plot([0, 1], [0, 1])

    apply_curve_style(line, CurveStyle(linewidth=2.0, linestyle=":", marker="球体（二维近似）",
                                       markersize=7.0))

    assert line.get_linestyle() == ":"
    assert line.get_linewidth() == pytest.approx(2.0)
    assert line.get_marker() == "o"
    assert line.get_markeredgewidth() >= 0.35


# ---------------------------------------------------------------- 界面
def test_curve_button_and_dialog_exist(qapp):
    module = ModDrtBatch()

    assert hasattr(module, "btn_curve_settings"), "第一行应当有曲线控制按钮"
    assert isinstance(module._curve_dialog, QDialog)
    assert module.btn_curve_settings.parentWidget() is module.dd_panel_view.parentWidget()


def test_render_style_offset_and_curve_style_moved_into_the_curve_dialog(qapp):
    module = ModDrtBatch()

    for name in ("dd_render_style", "cb_y_offset", "spin_y_offset", "dd_curve_style"):
        widget = getattr(module, name)
        assert _has_ancestor(widget, module._curve_dialog), f"{name} 应当移入曲线弹窗"
        assert not _has_ancestor(widget, module._plot_settings_dialog), f"{name} 不应留在 Plot Settings"


def test_line_and_marker_controls_exist_with_defaults(qapp):
    module = ModDrtBatch()

    for name in ("spin_line_width", "dd_line_style", "spin_alpha",
                 "dd_marker_shape", "spin_marker_size", "spin_marker_edge"):
        assert hasattr(module, name), name
        assert _has_ancestor(getattr(module, name), module._curve_dialog), name

    assert module.spin_line_width.value() == pytest.approx(1.2)
    assert module.spin_alpha.value() == pytest.approx(0.85)
    assert module.spin_marker_size.value() == pytest.approx(2.4)
    assert module.spin_marker_edge.value() == pytest.approx(0.0)
    assert module.dd_marker_shape.count() == len(MARKER_CHOICES)


def test_curve_dialog_layout_has_no_overlapping_cells(qapp):
    module = ModDrtBatch()
    layout = module._curve_dialog.layout()

    occupied = {}
    duplicates = []
    for index in range(layout.count()):
        row, column, _, _ = layout.getItemPosition(index)
        if (row, column) in occupied:
            duplicates.append((row, column))
        occupied[(row, column)] = index
    assert not duplicates, f"这些格子叠了多个控件: {duplicates}"


def test_rendering_uses_line_and_marker_settings(qapp, tmp_workdir):
    work = tmp_workdir / "eis"
    work.mkdir(parents=True, exist_ok=True)
    freq = np.logspace(4, -1, 25)
    omega = 2.0 * np.pi * freq
    for index in range(3):
        radius = 400.0 + 60.0 * index
        z = 10.0 + radius / (1 + (1j * omega * (radius * 0.02)) ** 0.85)
        rows = ["Freq/Hz,Z'/ohm,Z''/ohm"] + [
            f"{f:.6g},{zi.real:.6g},{zi.imag:.6g}" for f, zi in zip(freq, z)]
        (work / f"EIS-p-{index + 1}.csv").write_text(chr(10).join(rows) + chr(10),
                                                     encoding="utf-8")

    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "Nyquist Overlay" in text))
    module.spin_line_width.setValue(4.0)
    module.dd_line_style.setCurrentIndex(1)                       # 虚线
    module.dd_marker_shape.setCurrentIndex(
        module.dd_marker_shape.findText("球体（二维近似）"))
    module.spin_marker_size.setValue(9.0)

    module._render_current_view()

    line = module.ax.lines[0]
    assert line.get_linewidth() == pytest.approx(4.0)
    assert line.get_linestyle() == "--"
    assert line.get_marker() == "o"
    assert line.get_markersize() == pytest.approx(9.0)
    assert line.get_markeredgewidth() >= 0.35
