"""虚线网格开关：默认关闭（2D 热图不该被网格盖住），勾上后各视图恢复网格。

用户要求："在这个图中（2D 热图）的虚线网格不要有"。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch


def _drt_dir(tmp_workdir, count=5):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 30)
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
    module.resize(1200, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "2D Map" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    return module


def _grid_visible(ax) -> bool:
    return bool(any(line.get_visible() for line in ax.get_xgridlines()))


def test_grid_switch_exists_and_defaults_to_off(qapp):
    module = ModDrtBatch()

    assert hasattr(module, "cb_show_grid"), "应当有网格开关"
    assert module.cb_show_grid.isChecked() is False, "默认关闭（热图不要网格）"
    # 控件在 Plot Settings 弹窗里
    cursor = module.cb_show_grid.parentWidget()
    assert cursor is module._plot_settings_dialog


def test_heatmap_has_no_grid_by_default(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)

    module._render_current_view()

    assert not _grid_visible(module.ax), "2D 热图默认不应有虚线网格"


def test_grid_can_be_turned_back_on(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module.cb_show_grid.setChecked(True)

    module._render_current_view()

    assert _grid_visible(module.ax), "勾上后应当恢复网格"


def test_switch_also_controls_curve_views(qapp, tmp_workdir):
    """同一个开关对所有视图生效（默认关 -> 曲线图也没网格；勾上就有）。"""
    work = tmp_workdir / "eis"
    work.mkdir(parents=True, exist_ok=True)
    freq = np.logspace(4, -1, 20)
    theta = np.linspace(0.05, 0.95, 20) * np.pi
    with open(work / "EIS-p-1.csv", "w", encoding="utf-8") as handle:
        handle.write("Freq/Hz,Z'/ohm,Z''/ohm\n")
        for f, r, i_part in zip(freq, 500 * (1 - np.cos(theta)), -500 * np.sin(theta)):
            handle.write(f"{f:.6g},{r:.6g},{i_part:.6g}\n")

    module = ModDrtBatch()
    module.resize(1000, 800)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "Nyquist Overlay" in text))

    module._render_current_view()
    assert not _grid_visible(module.ax)

    module.cb_show_grid.setChecked(True)
    module._render_current_view()
    assert _grid_visible(module.ax)


def test_grid_switch_is_not_covered_and_is_clickable(qapp):
    """用户报告"显示虚线网格选不上" —— 根因是 **Close 按钮与勾选框占同一网格格**
    (6, 0, 1, 4)，按钮叠在上面把点击吃掉了。

    这里用三条可靠断言钉住：
    1. 弹窗布局里**没有**两个控件占同一格（重叠=点不到）；
    2. 勾选框可见且可用；
    3. 触发点击（`.click()`）能切换状态并引起重绘。
    """
    module = ModDrtBatch()
    dialog = module._plot_settings_dialog
    dialog.resize(640, 420)
    dialog.show()
    qapp.processEvents()

    layout = dialog.layout()
    occupied = {}
    duplicates = []
    for index in range(layout.count()):
        row, column, _, _ = layout.getItemPosition(index)
        if (row, column) in occupied:
            duplicates.append((row, column))
        occupied[(row, column)] = index
    assert not duplicates, f"这些格子里叠了多个控件（会把点击吃掉）: {duplicates}"

    assert module.cb_show_grid.isEnabled(), "勾选框应当可用"
    assert module.cb_show_grid.isVisibleTo(dialog), "勾选框应当在弹窗里可见"

    assert module.cb_show_grid.isChecked() is False
    module.cb_show_grid.click()
    qapp.processEvents()
    assert module.cb_show_grid.isChecked() is True, "点击后应当变成勾选状态"

    module.cb_show_grid.click()
    qapp.processEvents()
    assert module.cb_show_grid.isChecked() is False
