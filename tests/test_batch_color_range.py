"""色标范围钳制：手动设 0~20，超出范围用边界颜色（默认），越界颜色可自定义。

逻辑在 `style/colors.py`（纯函数，见 test_style.py）；这里测的是**界面接线**：
批量模块的 2D 热图是否真的按控件里的范围与颜色去画。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch


def _drt_dir(tmp_workdir, count=5, peak=60.0):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-4, 2, 50)
    for index in range(count):
        # 峰高逐步抬高：保证有值明显超过 20，便于验证"用上限颜色"
        gamma = peak * np.exp(-0.5 * ((np.log(tau) + 2 - 0.25 * index) / 0.6) ** 2) + 2 + 3 * index
        with open(work / f"EIS-p-{index + 1}_drt.csv", "w", encoding="utf-8") as handle:
            handle.write("Tau_s,Gamma_Ohm\n")
            for t, value in zip(tau, gamma):
                handle.write(f"{t:.6g},{value:.6g}\n")
    return work


def _prepared(tmp_workdir, style_keyword="2D Map"):
    work = _drt_dir(tmp_workdir)
    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if style_keyword in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    return module


def _contour(module):
    for collection in module.ax.collections:
        levels = getattr(collection, "levels", None)
        if levels is not None and len(levels) > 2:
            return collection
    return None


def test_controls_exist_for_range_and_out_of_range_colors(qapp):
    module = ModDrtBatch()

    for name in ("cb_cbar_manual", "spin_cbar_min", "spin_cbar_max",
                 "edit_under", "edit_over", "dd_curve_style"):
        assert hasattr(module, name), name
    assert module.cb_cbar_manual.isChecked() is False, "默认按数据自动取范围"


def test_manual_range_clamps_the_heatmap(qapp, tmp_workdir):
    module = _prepared(tmp_workdir)
    module.cb_cbar_manual.setChecked(True)
    module.spin_cbar_min.setValue(0.0)
    module.spin_cbar_max.setValue(20.0)

    module._render_current_view()

    contour = _contour(module)
    assert contour is not None, "应当画出热图"
    assert float(contour.levels[0]) == pytest.approx(0.0)
    assert float(contour.levels[-1]) == pytest.approx(20.0)


def test_auto_range_follows_the_data(qapp, tmp_workdir):
    module = _prepared(tmp_workdir)
    module.cb_cbar_manual.setChecked(False)

    module._render_current_view()

    contour = _contour(module)
    assert contour is not None
    assert float(contour.levels[-1]) > 20.0, "自动范围应当覆盖数据的实际最大值"


def test_under_and_over_colors_can_be_set_by_text(qapp, tmp_workdir):
    module = _prepared(tmp_workdir)
    module.cb_cbar_manual.setChecked(True)
    module.spin_cbar_min.setValue(0.0)
    module.spin_cbar_max.setValue(20.0)
    module.edit_under.setText("#00ff00")      # 低于下限 -> 绿
    module.edit_over.setText("0,0,255")       # 高于上限 -> 蓝（RGB 0~255）

    module._render_current_view()

    contour = _contour(module)
    assert contour is not None
    assert contour.cmap.get_under()[:3] == pytest.approx((0.0, 1.0, 0.0), abs=1e-6)
    assert contour.cmap.get_over()[:3] == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)
    assert contour.extend == "both", "自定义越界颜色时 colorbar 应当带箭头"


def test_blank_colors_mean_boundary_colors_of_the_colormap(qapp, tmp_workdir):
    module = _prepared(tmp_workdir)
    module.cb_cbar_manual.setChecked(True)
    module.spin_cbar_min.setValue(0.0)
    module.spin_cbar_max.setValue(20.0)
    module.edit_under.setText("")
    module.edit_over.setText("")

    module._render_current_view()

    contour = _contour(module)
    assert contour is not None
    assert contour.extend == "neither", "默认钳制不画箭头"
    assert contour.cmap.get_under()[:3] == pytest.approx(contour.cmap(0.0)[:3], abs=1e-6)
    assert contour.cmap.get_over()[:3] == pytest.approx(contour.cmap(1.0)[:3], abs=1e-6)


def test_log_reports_the_color_range(qapp, tmp_workdir):
    module = _prepared(tmp_workdir)
    module.cb_cbar_manual.setChecked(True)
    module.spin_cbar_min.setValue(0.0)
    module.spin_cbar_max.setValue(20.0)
    messages = []
    module.log_ready.connect(messages.append)

    module._render_current_view()

    assert any("色标" in message for message in messages), messages
    assert any("20" in message for message in messages), messages
