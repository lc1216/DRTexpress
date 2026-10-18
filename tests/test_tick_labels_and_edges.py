"""纵轴刻度数字显隐 + 标记是否描边。

用户要求：
1. 加控件控制**纵轴的数字**是否显示；
2. 加控件控制**点标记是否有边**。

顺带修掉一个真实缺陷：`_apply_scientific_grid` 在"等比例"分支里**提前 return**，
把字体/刻度/边框那一整套设置全跳过了 —— 所以之前"关掉纵轴数字"没有任何反应
（用户截图里等比例正是开着的）。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch
from style.axes import TextStyle, apply_text_and_frame
from style.curves import CurveStyle, draw_curve_with_style


def _axes():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    axes = Figure().add_subplot(111)
    axes.plot([0.0, 1.0], [0.0, 1.0])
    return axes


# ---------------------------------------------------------------- 纯逻辑
def test_tick_label_visibility_is_per_axis():
    axes = _axes()

    apply_text_and_frame(axes, TextStyle(show_tick_labels_x=True, show_tick_labels_y=False))

    assert axes.yaxis.get_major_ticks()[0].label1.get_visible() is False
    assert axes.xaxis.get_major_ticks()[0].label1.get_visible() is True


def test_tick_digits_are_independent_of_axis_labels():
    """关掉数字不等于关掉轴标题（两者是不同的东西）。"""
    axes = _axes()
    axes.set_ylabel("Potential (V)")

    apply_text_and_frame(axes, TextStyle(show_tick_labels_y=False, show_y_label=True))

    assert axes.yaxis.get_major_ticks()[0].label1.get_visible() is False
    assert axes.yaxis.label.get_visible() is True


def test_marker_edge_can_be_switched_off():
    kwargs = CurveStyle(marker="圆点", markeredgewidth=2.0, show_edge=False).as_plot_kwargs()

    assert kwargs["markeredgewidth"] == pytest.approx(0.0)
    assert kwargs["markeredgecolor"] == "none"


def test_sphere_edge_follows_the_same_switch():
    on = CurveStyle(marker="球体（3D 近似）", markersize=8.0).as_plot_kwargs()
    off = CurveStyle(marker="球体（3D 近似）", markersize=8.0, show_edge=False).as_plot_kwargs()

    assert on.get("markeredgecolor") != "none"
    assert off["markeredgecolor"] == "none" and off["markeredgewidth"] == 0.0


def test_sphere_without_edge_draws_no_rim_scatter_kwargs():
    import inspect

    source = inspect.getsource(draw_curve_with_style)
    assert 'edgecolors="none"' in source, "无边框模式下球体不应画暗边"


# ---------------------------------------------------------------- 界面
def _eis_dir(tmp_workdir, count=3):
    work = tmp_workdir / "eis"
    work.mkdir(parents=True, exist_ok=True)
    freq = np.logspace(4, -1, 20)
    omega = 2.0 * np.pi * freq
    for index in range(count):
        radius = 300.0 + 80.0 * index
        z = 10.0 + radius / (1 + (1j * omega * (radius * 0.02)) ** 0.85)
        rows = ["Freq/Hz,Z1,Z2"] + [
            f"{f:.6g},{zi.real:.6g},{zi.imag:.6g}" for f, zi in zip(freq, z)]
        (work / f"EIS-p-{index + 1}.csv").write_text(chr(10).join(rows) + chr(10),
                                                     encoding="utf-8")
    return work


def _nyquist_module(tmp_workdir):
    work = _eis_dir(tmp_workdir)
    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "Nyquist Overlay" in text))
    return module


def test_new_toggles_exist_with_defaults(qapp):
    module = ModDrtBatch()

    for name in ("cb_show_xtick_labels", "cb_show_ytick_labels", "cb_marker_edge"):
        assert hasattr(module, name), name
        assert getattr(module, name).isChecked() is True, name


def test_y_tick_digits_can_be_hidden_on_the_plot(qapp, tmp_workdir):
    module = _nyquist_module(tmp_workdir)
    module.cb_show_ytick_labels.setChecked(False)

    module._render_current_view()

    assert module.ax.yaxis.get_major_ticks()[0].label1.get_visible() is False
    assert module.ax.xaxis.get_major_ticks()[0].label1.get_visible() is True


def test_appearance_applies_even_with_equal_aspect_on(qapp, tmp_workdir):
    """回归：等比例分支曾提前 return，导致字体/刻度设置被静默跳过。"""
    module = _nyquist_module(tmp_workdir)
    module.cb_equal_aspect.setChecked(True)      # 默认就是开着的
    module.cb_y_offset.setChecked(False)         # 等比例需要没有纵向偏移
    module.spin_font_size.setValue(15.0)
    module.spin_spine_width.setValue(4.0)
    module.cb_show_ytick_labels.setChecked(False)

    module._render_current_view()

    assert module.ax.title.get_fontsize() == pytest.approx(15.0)
    assert module.ax.spines["left"].get_linewidth() == pytest.approx(4.0)
    assert module.ax.yaxis.get_major_ticks()[0].label1.get_visible() is False


def test_marker_edge_toggle_applies_to_the_curve(qapp, tmp_workdir):
    module = _nyquist_module(tmp_workdir)
    module.cb_marker_edge.setChecked(False)

    module._render_current_view()

    line = module.ax.lines[0]
    assert line.get_markeredgewidth() == pytest.approx(0.0)
    assert line.get_markeredgecolor() == "none"
