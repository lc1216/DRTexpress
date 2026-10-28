"""双击分流与"平头 + 越界颜色"。

用户要求：
1. 超范围的颜色要真正生效（截图里越界区域是白色 = 没上色）；
2. 把 Plot Settings 的内容改成**双击二维图**弹出，并取消第一行的 Plot 控件；
3. 双击**上下左右边框**时**不要**弹窗。
"""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from modules.drt_batch import ModDrtBatch
from style.colors import bake_boundary_colors, build_cmap


# ---------------------------------------------------------------- 边界色烘焙
def test_baking_replaces_both_ends_but_keeps_the_middle():
    base = build_cmap("coolwarm")

    baked = bake_boundary_colors(base, "#00ff88", "#b40927")

    assert tuple(round(float(v), 2) for v in baked(0.0)[:3]) == (0.0, 1.0, 0.53)
    assert tuple(round(float(v), 2) for v in baked(1.0)[:3]) == (0.71, 0.04, 0.15)
    assert tuple(round(float(v), 2) for v in baked(0.5)[:3]) == \
        tuple(round(float(v), 2) for v in base(0.5)[:3]), "中间颜色不该变"


def test_baking_without_colours_returns_the_same_object():
    base = build_cmap("coolwarm")
    assert bake_boundary_colors(base) is base


# ---------------------------------------------------------------- 渲染
def _map_module(tmp_workdir, scale=20.0):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 30)
    for index in range(5):
        peak = 25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
        rows = ["Tau_s,Gamma_Ohm"] + [
            f"{t:.6g},{value * scale:.6g}" for t, value in zip(tau, peak)]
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
    module.cb_cbar_manual.setChecked(True)
    module.spin_cbar_min.setValue(0.0)
    module.spin_cbar_max.setValue(200.0)
    return module


def test_flat_ends_still_paints_overflow_with_the_chosen_colour(qapp, tmp_workdir):
    """回归：平头（extend='neither'）时 contourf 不画超范围值 → 白色空洞，over 色没生效。"""
    module = _map_module(tmp_workdir)
    module.edit_over.setText("#b40927")
    module.cb_cbar_flat.setChecked(True)

    module._render_current_view()

    quad = module.ax.collections[0]
    cmap = quad.get_cmap()
    assert tuple(round(float(v), 2) for v in cmap(1.0)[:3]) == (0.71, 0.04, 0.15), \
        "色条顶端应当就是用户选的 over 颜色"
    data = np.asarray(quad.get_array().data)
    assert data.max() <= 200.0 + 1e-6, "数据应当被夹到上限，避免出现未填充空洞"


def test_sharp_ends_keep_the_arrow_behaviour(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module.edit_over.setText("#b40927")
    module.cb_cbar_flat.setChecked(False)

    module._render_current_view()

    assert module._colorbar.extend in ("max", "both"), module._colorbar.extend


# ---------------------------------------------------------------- 双击分流
class _Event:
    def __init__(self, inaxes, x, y, dblclick=True):
        self.dblclick = dblclick
        self.inaxes = inaxes
        self.x = x
        self.y = y


def _spy(module):
    """把五个弹窗入口都换成记录桩 —— 否则 headless 下 exec() 会一直阻塞。"""
    calls = []
    module._open_x_axis_dialog = lambda: calls.append("x")
    module._open_y_axis_dialog = lambda: calls.append("y")
    module._open_ratio_dialog = lambda: calls.append("ratio")
    module._open_plot_settings = lambda: calls.append("plot")
    module._open_colorbar_dialog = lambda: calls.append("colorbar")
    return calls


def _center_event(module):
    bbox = module.ax.bbox
    return _Event(module.ax, bbox.x0 + bbox.width / 2, bbox.y0 + bbox.height / 2)


def test_double_click_in_the_plot_area_opens_plot_settings(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module._render_current_view()
    calls = _spy(module)

    module._on_figure_double_click(_center_event(module))

    assert calls == ["plot"]


def test_double_click_on_the_x_axis_band_opens_the_x_dialog(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module._render_current_view()
    calls = _spy(module)
    bbox = module.ax.bbox

    # 底边内侧
    module._on_figure_double_click(_Event(module.ax, bbox.x0 + bbox.width / 2, bbox.y0 + 3))
    # 底边下方的刻度/标签区
    module._on_figure_double_click(_Event(module.ax, bbox.x0 + bbox.width / 2, bbox.y0 - 25))

    assert calls == ["x", "x"]


def test_double_click_on_the_y_axis_band_opens_the_y_dialog(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module._render_current_view()
    calls = _spy(module)
    bbox = module.ax.bbox

    module._on_figure_double_click(_Event(module.ax, bbox.x0 + 3, bbox.y0 + bbox.height / 2))
    module._on_figure_double_click(_Event(module.ax, bbox.x0 - 30, bbox.y0 + bbox.height / 2))

    assert calls == ["y", "y"]


def test_double_click_on_blank_area_opens_the_ratio_dialog(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module._render_current_view()
    calls = _spy(module)
    bbox = module.ax.bbox

    # 左上角远处的空白（远离两条轴带）
    module._on_figure_double_click(_Event(None, 2, bbox.y1 + 200))

    assert calls == ["ratio"]


@pytest.mark.parametrize("edge", ["top", "right"])
def test_double_click_on_the_top_or_right_spine_does_nothing(qapp, tmp_workdir, edge):
    module = _map_module(tmp_workdir)
    module._render_current_view()
    calls = _spy(module)

    bbox = module.ax.bbox
    points = {
        "right": (bbox.x1 - 1, bbox.y0 + bbox.height / 2),
        "top": (bbox.x0 + bbox.width / 2, bbox.y1 - 1),
    }
    x, y = points[edge]

    module._on_figure_double_click(_Event(module.ax, x, y))

    assert calls == [], f"双击 {edge} 边框不应弹窗"


def test_double_click_on_the_colorbar_opens_colorbar_settings(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module._render_current_view()
    calls = _spy(module)

    module._on_figure_double_click(_Event(module._colorbar.ax, 10, 10))

    assert calls == ["colorbar"]


def test_single_click_does_nothing(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module._render_current_view()
    calls = _spy(module)

    module._on_figure_double_click(_center_event(module, dblclick=False)
                                   if False else _Event(module.ax,
                                                        module.ax.bbox.x0 + 10,
                                                        module.ax.bbox.y0 + 10,
                                                        dblclick=False))

    assert calls == []


def test_plot_button_is_gone_from_the_first_row(qapp):
    module = ModDrtBatch()

    assert module.btn_plot_settings.isVisible() is False
    assert module.btn_plot_settings.parentWidget() is not module.dd_panel_view.parentWidget()
