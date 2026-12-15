"""颜色条外观：平头（无箭头）、手动刻度间隔、刻度长度/粗细、标签字号与字体。

用户要求：
1. 颜色条增加"非尖头"（平头）这个选择；
2. 可以手动设置颜色条的刻度间隔（如 0、50、100 … 等间隔）；
3. 颜色条刻度的大小、长度、数值字体的字号与种类都能控制；
4. 这些都通过**双击颜色条**弹窗控制。
"""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from matplotlib.figure import Figure

from modules.drt_batch import ModDrtBatch
from style.colorbar import (
    MAX_TICKS,
    ColorbarStyle,
    apply_colorbar_style,
    resolve_extend,
    tick_positions,
)


# ---------------------------------------------------------------- 手动刻度
def test_equal_interval_ticks_from_zero():
    assert tick_positions(0.0, 400.0, 50.0) == [0.0, 50.0, 100.0, 150.0, 200.0,
                                               250.0, 300.0, 350.0, 400.0]


def test_ticks_start_at_the_first_multiple_inside_the_range():
    ticks = tick_positions(12.0, 47.0, 10.0)

    # 严格等间隔：只有 20/30/40；不把 12 与 47 硬塞进来（那会破坏等间隔）
    assert ticks == [20.0, 30.0, 40.0]


def test_non_positive_step_means_automatic():
    assert tick_positions(0.0, 100.0, 0.0) is None
    assert tick_positions(0.0, 100.0, -5.0) is None


def test_degenerate_range_or_too_many_ticks_falls_back_to_auto():
    assert tick_positions(5.0, 5.0, 1.0) is None
    assert tick_positions(0.0, 1000.0, 0.1) is None, "间隔太细时应当交回自动"


def test_ticks_are_not_polluted_by_float_error():
    ticks = tick_positions(0.0, 1.0, 0.1)

    assert ticks[0] == 0.0
    assert all(abs(value - round(value, 3)) < 1e-12 for value in ticks)
    assert 0.30000000000000004 not in ticks


def test_max_ticks_boundary_is_respected():
    ticks = tick_positions(0.0, 100.0, 100.0 / (MAX_TICKS - 1))
    assert ticks is not None and len(ticks) <= MAX_TICKS + 2


# ---------------------------------------------------------------- 平头
def test_flat_ends_force_no_arrow():
    assert resolve_extend("both", flat_ends=True) == "neither"
    assert resolve_extend("max", flat_ends=True) == "neither"
    assert resolve_extend("both", flat_ends=False) == "both"
    assert resolve_extend("", flat_ends=False) == "neither"


# ---------------------------------------------------------------- 应用到颜色条
def _colorbar(extend="neither"):
    fig = Figure(figsize=(4.0, 3.0))
    ax = fig.add_subplot(111)
    mesh = ax.pcolormesh([[0.0, 1.0], [2.0, 3.0]], vmin=0.0, vmax=3.0)
    return fig, fig.colorbar(mesh, ax=ax, extend=extend)


def test_apply_sets_manual_ticks_and_tick_geometry():
    _fig, cbar = _colorbar()

    changed = apply_colorbar_style(
        cbar, ColorbarStyle(tick_step=1.0, tick_length=9.0, tick_width=2.0,
                            label_size=14.0))

    assert changed is True
    assert list(cbar.get_ticks()) == [0.0, 1.0, 2.0, 3.0]
    tick = cbar.ax.yaxis.get_major_ticks()[0]
    assert tick.tick1line.get_markersize() == pytest.approx(9.0)
    assert tick.tick1line.get_markeredgewidth() == pytest.approx(2.0)
    assert cbar.ax.yaxis.label.get_fontsize() == pytest.approx(14.0)


def test_apply_is_a_no_op_without_style():
    _fig, cbar = _colorbar()

    assert apply_colorbar_style(cbar, None) is False


def test_auto_step_keeps_matplotlib_ticks():
    _fig, cbar = _colorbar()
    before = list(cbar.get_ticks())

    apply_colorbar_style(cbar, ColorbarStyle(tick_step=0.0))

    assert list(cbar.get_ticks()) == before


# ---------------------------------------------------------------- 界面 / 双击
def test_colorbar_controls_exist(qapp):
    module = ModDrtBatch()

    for name in ("cb_cbar_flat", "spin_cbar_tick_step", "spin_cbar_tick_len",
                 "spin_cbar_tick_width", "spin_cbar_label_size", "dd_cbar_font"):
        assert hasattr(module, name), name

    assert module.cb_cbar_flat.isChecked() is False, "默认仍是尖头"
    assert module.spin_cbar_tick_step.value() == pytest.approx(0.0), "默认自动间隔"
    assert module.spin_cbar_tick_len.value() > 0
    assert module.spin_cbar_label_size.value() > 0
    assert module.dd_cbar_font.count() >= 1


def test_colorbar_style_reflects_the_controls(qapp):
    module = ModDrtBatch()
    module.cb_cbar_flat.setChecked(True)
    module.spin_cbar_tick_step.setValue(50.0)
    module.spin_cbar_tick_len.setValue(6.0)
    module.spin_cbar_tick_width.setValue(1.5)
    module.spin_cbar_label_size.setValue(13.0)

    style = module._colorbar_style()

    assert style.flat_ends is True
    assert style.tick_step == pytest.approx(50.0)
    assert style.tick_length == pytest.approx(6.0)
    assert style.tick_width == pytest.approx(1.5)
    assert style.label_size == pytest.approx(13.0)


def test_double_click_handler_is_registered_and_opens_the_dialog(qapp, monkeypatch):
    module = ModDrtBatch()
    calls = []
    monkeypatch.setattr(module, "_open_colorbar_dialog", lambda: calls.append("colorbar"))
    # 轴/画框窗口也要换成桩：假事件没有真实坐标时会被判到 "outside"，
    # 若调用真入口就会 exec() 模态窗，headless 下直接挂死（踩过）。
    monkeypatch.setattr(module, "_open_plot_settings", lambda: calls.append("plot"))
    monkeypatch.setattr(module, "_open_x_axis_dialog", lambda: calls.append("x"))
    monkeypatch.setattr(module, "_open_y_axis_dialog", lambda: calls.append("y"))
    monkeypatch.setattr(module, "_open_ratio_dialog", lambda: calls.append("ratio"))

    class _Event:
        dblclick = True
        inaxes = None
        x = 0.0
        y = 0.0

    # 没有颜色条时不该弹颜色条窗口（空白处会弹 Ratio，这属于另一条路由）
    module._colorbar = None
    module._on_figure_double_click(_Event())
    assert "colorbar" not in calls, calls

    # 有颜色条、且双击落在它的轴上 → 打开颜色条弹窗
    class _Bar:
        class ax:  # noqa: N801 - 模拟 Colorbar 的 ax 属性
            pass

    module._colorbar = _Bar()
    event = _Event()
    event.inaxes = module._colorbar.ax
    calls.clear()
    module._on_figure_double_click(event)
    assert calls == ["colorbar"]


# ---------------------------------------------------------------- 真实渲染
def _render_map(tmp_workdir):
    """造一张 γ 落在 0~400 附近的 2D 图（对齐用户真实量级，方便测 50 的间隔）。"""
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 30)
    for index in range(5):
        peak = 25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
        gamma = peak * 15.0          # 约 30 ~ 405
        rows = ["Tau_s,Gamma_Ohm"] + [
            f"{t:.6g},{value:.6g}" for t, value in zip(tau, gamma)]
        (work / f"EIS-p-{index + 1}_drt.csv").write_text(chr(10).join(rows) + chr(10),
                                                         encoding="utf-8")

    module = ModDrtBatch()
    module.resize(1300, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "2D Map" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    module._render_current_view()          # 控件信号现在是防抖的，显式渲染一次
    return module


def test_flat_ends_remove_the_arrows_even_with_custom_overflow_colours(qapp, tmp_workdir):
    module = _render_map(tmp_workdir)
    # 自定义 under 颜色会让 extend 变成 both（两端带箭头）
    module.edit_under.setText("#00FF00")
    module._render_current_view()
    assert module._colorbar.extend == "both"

    module.cb_cbar_flat.setChecked(True)
    module._render_current_view()

    assert module._colorbar.extend == "neither", "平头后不应再有箭头"


def test_manual_tick_step_is_applied_to_the_rendered_colorbar(qapp, tmp_workdir):
    module = _render_map(tmp_workdir)
    module.cb_cbar_flat.setChecked(True)
    module.spin_cbar_tick_step.setValue(50.0)

    module._render_current_view()

    ticks = list(module._colorbar.get_ticks())
    assert ticks, "应当有刻度"
    assert all(abs(value % 50.0) < 1e-6 for value in ticks), ticks
    assert len(ticks) <= 12, ticks


def test_colorbar_tick_geometry_and_label_size_are_applied(qapp, tmp_workdir):
    module = _render_map(tmp_workdir)
    module.spin_cbar_tick_len.setValue(8.0)
    module.spin_cbar_tick_width.setValue(1.6)
    module.spin_cbar_label_size.setValue(14.0)

    module._render_current_view()

    tick = module._colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick.tick1line.get_markersize() == pytest.approx(8.0)
    assert tick.tick1line.get_markeredgewidth() == pytest.approx(1.6)
    assert module._colorbar.ax.yaxis.label.get_fontsize() == pytest.approx(14.0)


def test_tick_number_size_is_independent_of_the_label_size(qapp, tmp_workdir):
    """回归：标签窗与 §54 的"刻度数字字号"曾同名（spin_cbar_label_size），
    后者被覆盖后"调了没反应"。现在两者分开。"""
    module = _render_map(tmp_workdir)
    module.spin_cbar_label_size.setValue(26.0)          # 标签字号（标签窗）
    module.spin_cbar_tick_font_size.setValue(9.0)       # 刻度数字字号（颜色条窗）

    module._render_current_view()

    assert module._colorbar.ax.yaxis.label.get_fontsize() == pytest.approx(26.0)
    assert module._colorbar.ax.yaxis.get_major_ticks()[0].label1.get_fontsize() \
        == pytest.approx(9.0)


def test_colorbar_label_family_comes_from_the_label_dialog(qapp, tmp_workdir):
    """回归：标签字体曾只读"刻度字体"下拉，标签窗里的字体下拉完全没生效。"""
    module = _render_map(tmp_workdir)
    index = module.dd_cbar_label_font.findText("Arial")
    assert index >= 0, "Arial 应当在下拉里"
    module.dd_cbar_label_font.setCurrentIndex(index)

    module._render_current_view()

    assert module._colorbar.ax.yaxis.label.get_fontfamily() == ["Arial"]


def test_tick_font_and_label_font_are_independent(qapp, tmp_workdir):
    """用户要求：颜色条的**刻度数字字体**与**标签字体**分开、都能单独控制。

    这里刻意选两个不同的字体（下拉里的第 0 / 第 1 项），
    避免硬编码字体名在某些机器上不存在。
    """
    module = _render_map(tmp_workdir)
    tick_font = module.dd_cbar_font.itemText(0)
    label_font = module.dd_cbar_label_font.itemText(1)
    assert tick_font != label_font, "测试前提：下拉里至少有两个不同字体"
    module.dd_cbar_font.setCurrentIndex(0)
    module.dd_cbar_label_font.setCurrentIndex(1)

    module._render_current_view()

    tick = module._colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick.label1.get_fontfamily() == [tick_font], "刻度数字用刻度字体"
    assert module._colorbar.ax.yaxis.label.get_fontfamily() == [label_font], \
        "标签用标签字体，且不跟随刻度字体"


# ------------------------------------------------- 间距（与图的横向距离）
def test_pad_control_increases_the_gap_between_plot_and_colorbar(qapp, tmp_workdir):
    module = _render_map(tmp_workdir)
    gaps = []
    for pad in (0.02, 0.12):
        module.spin_cbar_pad.setValue(pad)
        module._render_current_view()
        main = module.ax.get_position()
        bar = module._colorbar.ax.get_position()
        gaps.append(bar.x0 - (main.x0 + main.width))

    assert gaps[1] > gaps[0] + 0.03, f"间距没有变大：{gaps}"


def test_pad_defaults_and_range(qapp):
    module = ModDrtBatch()
    assert module.spin_cbar_pad.value() == pytest.approx(0.02)
    assert module.spin_cbar_pad.minimum() == pytest.approx(0.0)
    assert module.spin_cbar_pad.maximum() >= 0.3


# --------------------------------- 每个带色条的风格都必须真的套用设置
@pytest.mark.parametrize("style_keyword", ["2D Map", "3D Relief"])
def test_every_style_applies_the_colorbar_settings(qapp, tmp_workdir, style_keyword):
    """回归：曾经只有部分分支调用了 apply_colorbar_style / 用了旧参数。

    现在统一走 `_create_colorbar`，这里逐风格验证：
    平头、刻度长度、刻度粗细、数字字号四项都要落到色条上。
    """
    module = _render_map(tmp_workdir)
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if style_keyword in text))
    module.cb_cbar_flat.setChecked(True)
    module.spin_cbar_tick_len.setValue(7.5)
    module.spin_cbar_tick_width.setValue(1.9)
    module.spin_cbar_tick_font_size.setValue(14.0)

    module._render_current_view()

    colorbar = module._colorbar
    assert colorbar is not None, f"{style_keyword} 应当有颜色条"
    assert colorbar.extend == "neither", f"{style_keyword}: 平头未生效（{colorbar.extend}）"
    tick = colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick.tick1line.get_markersize() == pytest.approx(7.5), style_keyword
    assert tick.tick1line.get_markeredgewidth() == pytest.approx(1.9), style_keyword
    assert tick.label1.get_fontsize() == pytest.approx(14.0), style_keyword


def test_style_without_colorbar_clears_the_stale_reference(qapp, tmp_workdir):
    """不画颜色条的风格（Plane Curve）渲染后，`_colorbar` 必须是 None。"""
    module = _render_map(tmp_workdir)          # 先渲染 2D Map，产生一个颜色条
    assert module._colorbar is not None
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "Plane Curve" in text))

    module._render_current_view()

    assert module._colorbar is None, "不画颜色条时不应残留旧引用"


def test_ridge_has_a_step_index_colorbar(qapp, tmp_workdir):
    """山脉图用颜色编码"第几条谱"，因此必须有色标（用户指出缺色标）。"""
    module = _render_map(tmp_workdir)
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "Ridge" in text))

    module._render_current_view()

    colorbar = module._colorbar
    assert colorbar is not None, "山脉图应当有颜色条"
    assert "Step index" in colorbar.ax.get_ylabel()
    ticks = [float(value) for value in colorbar.get_ticks()]
    assert len(ticks) >= 3 and ticks[0] == pytest.approx(0.0)
    # 色标与主图等高且居中
    main = module.ax.get_position()
    bar = colorbar.ax.get_position()
    assert bar.height == pytest.approx(main.height, abs=1e-3)
    assert (main.x0 + bar.x1) / 2 == pytest.approx(0.5, abs=0.05)


# ------------------------------------------------ 标签不被默认值覆盖 / 图组居中
@pytest.mark.parametrize("style_keyword", ["2D Map", "3D Relief"])
def test_custom_label_is_not_overwritten_by_the_default(qapp, tmp_workdir, style_keyword):
    """回归：`cbar.set_label(默认名)` 曾经在套样式**之后**执行，把自定义内容顶掉了。"""
    module = _render_map(tmp_workdir)
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if style_keyword in text))
    module.edit_cbar_label.setText("aOB test")
    module.spin_cbar_label_size.setValue(16.0)

    module._render_current_view()

    colorbar = module._colorbar
    assert colorbar.ax.get_ylabel() == "aOB test", colorbar.ax.get_ylabel()
    label = colorbar.ax.yaxis.label
    assert label.get_fontsize() == pytest.approx(16.0)
    assert label.get_visible() is True


def test_default_label_is_used_when_the_field_is_empty(qapp, tmp_workdir):
    module = _render_map(tmp_workdir)
    module.edit_cbar_label.setText("")          # 留空 = 用默认列名

    module._render_current_view()

    assert module._colorbar.ax.get_ylabel() == "Gamma_Ohm"


@pytest.mark.parametrize("style_keyword", ["2D Map", "3D Relief"])
def test_plot_and_colorbar_group_is_centred(qapp, tmp_workdir, style_keyword):
    """用户要求：不要因为横纵比例/色条占位把整张图推偏右。"""
    module = _render_map(tmp_workdir)
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if style_keyword in text))

    module._render_current_view()

    main = module.ax.get_position()
    bar = module._colorbar.ax.get_position()
    center = (main.x0 + bar.x1) / 2.0
    assert center == pytest.approx(0.5, abs=0.05), f"{style_keyword} 图组未居中：{center:.3f}"


# ------------------------------------------------ 纵向长短（与图等高 = 0）
def test_shrink_default_means_same_height_as_the_plot(qapp):
    module = ModDrtBatch()
    assert module.spin_cbar_shrink.value() == pytest.approx(0.0)
    assert "与图等高" in module._colorbar_style().describe()


@pytest.mark.parametrize("shrink", [0.0, 0.6, 0.3])
def test_shrink_controls_the_colorbar_height(qapp, tmp_workdir, shrink):
    module = _render_map(tmp_workdir)
    module.spin_cbar_shrink.setValue(shrink)

    module._render_current_view()

    main = module.ax.get_position()
    bar = module._colorbar.ax.get_position()
    ratio = bar.height / main.height
    if shrink <= 0:
        assert ratio > 0.9, f"0 应当与图等高，实际 {ratio:.2f}"
    else:
        assert ratio < 0.9, f"{shrink} 应当明显更短，实际 {ratio:.2f}"
        # 收缩后纵向仍居中
        assert bar.y0 + bar.height / 2 == pytest.approx(
            main.y0 + main.height / 2, abs=0.06)


def test_flat_ends_still_work_with_custom_overflow_colour(qapp, tmp_workdir):
    """用户遇到的场景：设了越界颜色（extend=both）后，勾平头应当消掉箭头。"""
    module = _render_map(tmp_workdir)
    module.edit_over.setText("#b40927")

    module.cb_cbar_flat.setChecked(False)
    module._render_current_view()
    assert module._colorbar.extend in ("both", "max"), module._colorbar.extend

    module.cb_cbar_flat.setChecked(True)
    module._render_current_view()
    assert module._colorbar.extend == "neither", "平头未生效"


# ------------------------------------------------ 刻度方向 / 刻度颜色
@pytest.mark.parametrize("index,expected_dir,none_length", [
    (0, "out", False),
    (1, "in", False),
    (2, "out", True),          # "不显示" 用 length=0 表达，direction 退回 out
])
def test_colorbar_tick_direction(qapp, tmp_workdir, index, expected_dir, none_length):
    module = _render_map(tmp_workdir)
    module.dd_cbar_tick_dir.setCurrentIndex(index)

    module._render_current_view()

    tick = module._colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick._tickdir == expected_dir
    if none_length:
        assert tick.tick1line.get_markersize() == pytest.approx(0.0)
    else:
        assert tick.tick1line.get_markersize() > 0


def test_colorbar_tick_colour_applies_to_the_lines_only(qapp, tmp_workdir):
    module = _render_map(tmp_workdir)
    module._cbar_tick_color = "#ff0000"

    module._render_current_view()

    tick = module._colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick.tick1line.get_color() == "#ff0000"
    # 数字颜色不该被改（用户要的是"刻度颜色"）
    assert tick.label1.get_color() != "#ff0000"


def test_colorbar_tick_colour_defaults_to_black(qapp):
    module = ModDrtBatch()
    assert module._colorbar_style().tick_color == ""
    assert module._colorbar_style().tick_direction == "out"


def test_tick_colour_button_always_opens_the_picker(qapp, tmp_workdir, monkeypatch):
    """回归：按钮曾经是"开关"，选完颜色再点一次就把颜色清掉，像"选择失效"。"""
    from PyQt6.QtGui import QColor

    from modules import drt_batch as batch

    module = _render_map(tmp_workdir)
    monkeypatch.setattr(batch.QColorDialog, "getColor",
                        staticmethod(lambda *a, **k: QColor("#1e90ff")))

    module.btn_cbar_tick_color.click()
    first = module._colorbar.ax.yaxis.get_major_ticks()[0].tick1line.get_color()
    assert first == "#1e90ff"
    assert module.btn_cbar_tick_color.text() == "#1e90ff"

    # 再点一次：应该继续取色（同一个色），而不是清空
    module.btn_cbar_tick_color.click()
    second = module._colorbar.ax.yaxis.get_major_ticks()[0].tick1line.get_color()
    assert second == "#1e90ff", "第二次点击不应把颜色清掉"


def test_tick_colour_reset_button_restores_black(qapp, tmp_workdir, monkeypatch):
    from PyQt6.QtGui import QColor

    from modules import drt_batch as batch

    module = _render_map(tmp_workdir)
    monkeypatch.setattr(batch.QColorDialog, "getColor",
                        staticmethod(lambda *a, **k: QColor("#1e90ff")))
    module.btn_cbar_tick_color.click()

    module.btn_cbar_tick_color_reset.click()

    tick = module._colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick.tick1line.get_color() in ("black", "#000000")
    assert module.btn_cbar_tick_color.text() == "默认黑"


def test_tick_colour_survives_extra_redraws(qapp, tmp_workdir):
    """颜色写在 tick artist 上，多次 draw 后不能丢。"""
    module = _render_map(tmp_workdir)
    module._cbar_tick_color = "#ff0000"

    module._render_current_view()
    module.canvas.draw()
    module.canvas.draw()

    tick = module._colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick.tick1line.get_color() == "#ff0000"


def test_tick_colour_is_actually_visible_in_the_final_canvas(qapp, tmp_workdir):
    """回归：直接 `line.set_color()` 会被 `Colorbar.update_ticks()` 在绘制时冲掉，

    而且 `direction='in'` 的刻度 zorder 低于色块会被整片颜色盖住 ——
    两者都会让"改了颜色但画面没变化"。这里数像素，确保真的画出来了。
    """
    import numpy as np

    module = _render_map(tmp_workdir)
    module.spin_cbar_tick_len.setValue(12.0)
    module.spin_cbar_tick_width.setValue(2.0)
    module.dd_cbar_tick_dir.setCurrentIndex(1)        # 向内
    module._cbar_tick_color = "#00ff00"               # 纯绿，便于计数

    module._render_current_view()

    buffer = np.asarray(module.canvas.buffer_rgba())[:, :, :3]
    green = int(((buffer[:, :, 1] > 200) & (buffer[:, :, 0] < 80)
                 & (buffer[:, :, 2] < 80)).sum())
    assert green > 50, f"画面上几乎看不到绿色刻度线（{green} 个像素）"


def test_tick_colour_lines_are_above_the_colour_mesh(qapp, tmp_workdir):
    module = _render_map(tmp_workdir)
    module.dd_cbar_tick_dir.setCurrentIndex(1)
    module._cbar_tick_color = "#00ff00"

    module._render_current_view()

    tick = module._colorbar.ax.yaxis.get_major_ticks()[0]
    assert tick.tick1line.get_zorder() >= 10.0, "向内刻度必须画在色块之上"
