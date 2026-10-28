"""横/纵轴显示范围：新增 `📐 Axes` 按钮 + 弹窗；Colormap 迁进 Plot Settings 弹窗。

用户要求：
1. 左图（2D 图）增加控制横轴/纵轴刻度的控件，点击弹出窗口设置显示范围；
2. 把 Colormap 迁到"控制颜色的控件"里（即 Plot Settings 弹窗）。

对数轴约定见 `style/axes.py`：勾"X 按 log10 输入"时，输入 -6~2 表示 1e-6~1e2。
"""

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog

from modules.drt_batch import ModDrtBatch


def _has_ancestor(widget, ancestor) -> bool:
    cursor = widget
    while cursor is not None:
        if cursor is ancestor:
            return True
        cursor = cursor.parentWidget()
    return False


def _drt_dir(tmp_workdir, count=4):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 40)
    for index in range(count):
        gamma = 25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.2 * index) / 0.6) ** 2) + 2.0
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


def test_colormap_moved_into_the_plot_settings_dialog(qapp):
    module = ModDrtBatch()

    assert _has_ancestor(module.dd_cmap, module._plot_settings_dialog), \
        "Colormap 应当迁进 Plot Settings 弹窗"
    assert module.dd_cmap.parentWidget() is not module.dd_panel_view.parentWidget(), \
        "Colormap 不应再留在第一行"


def test_axis_button_and_dialog_exist(qapp):
    module = ModDrtBatch()

    # 按钮已按用户要求取消：Axes 改由**双击横轴/纵轴/图面空白**打开
    assert hasattr(module, "btn_axis_range")
    assert module.btn_axis_range.isVisible() is False, "Axes 按钮应当已被取消显示"
    assert module.btn_axis_range.parentWidget() is not module.dd_panel_view.parentWidget(), \
        "Axes 按钮不应再占据第一行"

    assert isinstance(module._axis_dialog, QDialog)
    # 注意：cb_axis_y_log10 已按用户要求删除；Ratio(H:W) 的两个数值框移到了本弹窗
    for name in ("cb_axis_manual", "spin_axis_x_min", "spin_axis_x_max",
                 "spin_axis_y_min", "spin_axis_y_max", "cb_axis_x_log10",
                 "spin_aspect_h", "spin_aspect_w"):
        assert hasattr(module, name), name
    assert not hasattr(module, "cb_axis_y_log10"), "Y 按 log10 的控件应当已删除"


def test_manual_range_is_applied_to_the_map(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    # 拆窗后 X / Y 各有手动开关，两个都要勾
    module.cb_axis_x_manual.setChecked(True)
    module.cb_axis_y_manual.setChecked(True)
    module.spin_axis_x_min.setValue(-4.0)      # log10 输入
    module.spin_axis_x_max.setValue(1.0)
    module.cb_axis_x_log10.setChecked(True)
    module.spin_axis_y_min.setValue(0.0)
    module.spin_axis_y_max.setValue(30.0)

    module._render_current_view()

    x_low, x_high = module.ax.get_xlim()
    y_low, y_high = module.ax.get_ylim()
    assert x_low == pytest.approx(1e-4, rel=1e-6)
    assert x_high == pytest.approx(1e1, rel=1e-6)
    assert y_low == pytest.approx(0.0)
    assert y_high == pytest.approx(30.0)


def test_auto_mode_leaves_the_range_to_the_data(qapp, tmp_workdir):
    module = _map_module(tmp_workdir)
    module.cb_axis_manual.setChecked(False)

    module._render_current_view()

    x_low, x_high = module.ax.get_xlim()
    assert x_low < 1e-4 and x_high > 1e1, (x_low, x_high)   # 覆盖数据实际范围


def test_button_summarises_the_range(qapp):
    module = ModDrtBatch()
    module.cb_axis_x_manual.setChecked(True)
    module.cb_axis_y_manual.setChecked(True)
    module.spin_axis_x_min.setValue(-3.0)
    module.spin_axis_x_max.setValue(0.5)
    module.spin_axis_y_min.setValue(1.0)
    module.spin_axis_y_max.setValue(20.0)

    module._refresh_axis_button()

    text = module.btn_axis_range.text()
    assert "-3" in text and "0.5" in text and "20" in text, text
    assert "log10" in text, "X 默认按 log10 输入，按钮上应写明"


def test_axis_limits_helper_returns_none_when_auto(qapp):
    module = ModDrtBatch()

    assert module.cb_axis_x_manual.isChecked() is False, "默认自动"
    assert module.cb_axis_y_manual.isChecked() is False, "默认自动"
    assert module._axis_limits() is None

    module.cb_axis_x_manual.setChecked(True)
    only_x = module._axis_limits()
    assert only_x is not None and only_x.has_x and not only_x.has_y, "只勾 X 不应固定 Y"

    module.cb_axis_y_manual.setChecked(True)
    limits = module._axis_limits()
    assert limits is not None and limits.has_x and limits.has_y
