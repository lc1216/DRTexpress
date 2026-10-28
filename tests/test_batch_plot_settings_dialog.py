"""绘图设置收进一个弹窗：第一行只留一个按钮，其余设置都在弹窗里。

用户要求：把第二行起的所有绘图控件（纵向偏移/等比例/Ratio/色标范围/under·over/Curve Style）
收成一个控件，点击弹出窗口设置，并把它放在第一行（Display View | Render Style | Colormap）那一栏。

断言方式说明：不用 `window()`（QDialog 的父窗口也是主窗口，父子窗口之间不可靠），
改为**沿 parent 链找祖先**——控件在子布局里也能被正确判定。
"""

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog

from modules.drt_batch import ModDrtBatch

MOVED_WIDGETS = (
    "cb_equal_aspect",
    "cb_cbar_manual", "spin_cbar_min", "spin_cbar_max",
    "edit_under", "edit_over",
)
# 注意：cb_y_offset / spin_y_offset / dd_curve_style 已按用户要求再移入**曲线弹窗**
# （见 tests/test_curve_dialog.py），不在本列表里。
# 注意：spin_aspect_h / spin_aspect_w（Ratio H:W）已按用户要求再移入 Axis Range 弹窗，
# 因此不在本列表里 —— 它们的归属由 tests/test_voltage_axis.py 覆盖。
STAYS_ON_PANEL = ("dd_panel_view",)
# 注意：dd_cmap 已迁入 Plot Settings 弹窗；dd_render_style 已迁入**曲线弹窗**，
# 都不再属于第一行（第一行现在是 Display View + 三个按钮）。


def _has_ancestor(widget, ancestor) -> bool:
    cursor = widget
    while cursor is not None:
        if cursor is ancestor:
            return True
        cursor = cursor.parentWidget()
    return False


def test_all_settings_live_inside_the_dialog(qapp):
    module = ModDrtBatch()
    dialog = module._plot_settings_dialog

    assert isinstance(dialog, QDialog), "应当是真正的弹窗"
    missing = [name for name in MOVED_WIDGETS
               if not _has_ancestor(getattr(module, name), dialog)]
    assert not missing, f"这些控件应当搬进弹窗: {missing}"


def test_first_row_has_the_view_controls(qapp):
    module = ModDrtBatch()
    dialog = module._plot_settings_dialog

    # Plot 按钮已按用户要求取消：Plot Settings 改为**双击绘图区**打开
    assert hasattr(module, "btn_plot_settings")
    assert module.btn_plot_settings.isVisible() is False, "Plot 按钮应当已被取消显示"
    assert module.btn_plot_settings.parentWidget() is not module.dd_panel_view.parentWidget(), \
        "Plot 按钮不应再占据第一行"

    container = module.dd_panel_view.parentWidget()
    for name in STAYS_ON_PANEL:
        widget = getattr(module, name)
        assert widget.parentWidget() is container, f"{name} 应当留在第一行"
        assert not _has_ancestor(widget, dialog), f"{name} 不应被搬进弹窗"


def test_button_summarises_non_default_settings(qapp):
    module = ModDrtBatch()
    assert "Plot Settings" in module.btn_plot_settings.text()

    module.cb_y_offset.setChecked(True)
    module.spin_y_offset.setValue(75.0)
    module.cb_cbar_manual.setChecked(True)
    module.spin_cbar_max.setValue(30.0)
    module._refresh_plot_settings_button()

    text = module.btn_plot_settings.text()
    assert "75" in text and "30" in text, text


def test_settings_still_drive_the_rendering(qapp, tmp_workdir):
    """控件搬家后渲染仍读得到这些设置（用**完全相同**的两条谱，差值就只剩偏移量）。"""
    work = tmp_workdir / "eis"
    work.mkdir(parents=True, exist_ok=True)
    theta = np.linspace(0.02, 0.98, 30) * np.pi
    freq = np.logspace(4, -1, 30)
    real = 500.0 * (1.0 - np.cos(theta))
    imag = -500.0 * np.sin(theta)
    for index in range(2):
        with open(work / f"EIS-p-{index + 1}.csv", "w", encoding="utf-8") as handle:
            handle.write("Freq/Hz,Z'/ohm,Z''/ohm\n")
            for f, r, i_part in zip(freq, real, imag):
                handle.write(f"{f:.6g},{r:.6g},{i_part:.6g}\n")

    module = ModDrtBatch()
    module.resize(1000, 800)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "Nyquist Overlay" in text))
    module.cb_y_offset.setChecked(True)
    module.spin_y_offset.setValue(125.0)

    module._render_current_view()

    curves = [np.asarray(line.get_ydata(), dtype=float) for line in module.ax.lines]
    assert len(curves) == 2
    assert float(np.mean(curves[1] - curves[0])) == pytest.approx(125.0, rel=1e-6)
