"""标记分二维/三维；"球体（3D 近似）"用三层叠加伪造球面明暗。

用户要求："标记分成二维和三维，球的标记如右图，这种三维效果的球"。

诚实说明：matplotlib 的 marker 不支持真正的球面明暗/渐变，这里是**视觉近似** ——
底盘（本曲线颜色）+ 压暗描边 + 偏左上小高光，三者合成"有明暗的球"。
"""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from matplotlib.figure import Figure

from modules.drt_batch import ModDrtBatch
from style.curves import (
    MARKER_CHOICES,
    CurveStyle,
    draw_curve_with_style,
    is_sphere3d_marker,
    is_sphere_marker,
    resolve_marker,
    shade_color,
)


# ---------------------------------------------------------------- 纯逻辑
def test_marker_catalogue_has_both_2d_and_3d_spheres():
    labels = [label for label, _ in MARKER_CHOICES]

    assert "球体（二维近似）" in labels
    assert "球体（3D 近似）" in labels
    assert is_sphere_marker("球体（二维近似）") is True
    assert is_sphere3d_marker("球体（3D 近似）") is True
    assert is_sphere3d_marker("球体（二维近似）") is False
    assert resolve_marker("球体（3D 近似）") == "o"


def test_shade_color_darkens_the_colour():
    dark = shade_color("#ff0000", 0.5)

    assert dark[0] == pytest.approx(0.5)
    assert dark[1] == pytest.approx(0.0)
    assert dark[2] == pytest.approx(0.0)


def test_plain_marker_draws_one_artist_with_markers():
    axes = Figure().add_subplot(111)

    draw_curve_with_style(axes, np.array([0.0, 1.0]), np.array([0.0, 1.0]),
                          "red", CurveStyle(marker="圆点", markersize=5.0))

    assert len(axes.collections) == 0, "普通标记不该产生额外的散点层"
    assert len(axes.lines) == 1
    assert axes.lines[0].get_marker() == "o"


def test_3d_sphere_draws_three_layers_per_curve():
    """底盘 + 描边（同一个 scatter）+ 高光（第二个 scatter）。"""
    axes = Figure().add_subplot(111)

    draw_curve_with_style(axes, np.array([0.0, 1.0]), np.array([0.0, 1.0]),
                          "red", CurveStyle(marker="球体（3D 近似）", markersize=8.0))

    assert len(axes.lines) == 1
    assert axes.lines[0].get_marker() == "None", "球体模式下线本身不带标记"
    assert len(axes.collections) == 2, "应当有底盘与高光两层散点"


def test_3d_sphere_highlight_is_offset_from_the_centre():
    """高光必须偏移（否则看起来像甜甜圈 —— 第一版就是这样）。"""
    axes = Figure().add_subplot(111)

    draw_curve_with_style(axes, np.array([0.5]), np.array([0.5]),
                          "red", CurveStyle(marker="球体（3D 近似）", markersize=10.0))

    base, highlight = axes.collections
    base_xy = base.get_offsets()[0]
    highlight_xy = highlight.get_offsets()[0]
    # offsets 是数据坐标（相同），位移体现在 transform 上
    assert tuple(base_xy) == pytest.approx(tuple(highlight_xy))
    assert highlight.get_transform() is not base.get_transform(), "高光应当带额外位移变换"


# ---------------------------------------------------------------- 界面渲染
def test_batch_overlay_uses_the_3d_sphere_layers(qapp, tmp_workdir):
    work = tmp_workdir / "eis"
    work.mkdir(parents=True, exist_ok=True)
    freq = np.logspace(4, -1, 20)
    omega = 2.0 * np.pi * freq
    for index in range(3):
        radius = 300.0 + 80.0 * index
        z = 10.0 + radius / (1 + (1j * omega * (radius * 0.02)) ** 0.85)
        rows = ["Freq/Hz,Z1,Z2"] + [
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
    module.dd_marker_shape.setCurrentIndex(
        module.dd_marker_shape.findText("球体（3D 近似）"))
    module.spin_marker_size.setValue(8.0)

    module._render_current_view()

    assert len(module.ax.collections) == 2 * 3, "每条谱线两层散点（底盘 + 高光）"
    assert all(line.get_marker() == "None" for line in module.ax.lines)


def test_switching_back_to_2d_marker_removes_extra_layers(qapp, tmp_workdir):
    work = tmp_workdir / "eis2"
    work.mkdir(parents=True, exist_ok=True)
    freq = np.logspace(4, -1, 15)
    omega = 2.0 * np.pi * freq
    for index in range(2):
        radius = 300.0 + 80.0 * index
        z = 10.0 + radius / (1 + (1j * omega * (radius * 0.02)) ** 0.85)
        rows = ["Freq/Hz,Z1,Z2"] + [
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
    module.dd_marker_shape.setCurrentIndex(module.dd_marker_shape.findText("球体（3D 近似）"))
    module._render_current_view()
    assert len(module.ax.collections) == 4

    module.dd_marker_shape.setCurrentIndex(module.dd_marker_shape.findText("圆点"))
    module._render_current_view()

    assert len(module.ax.collections) == 0, "切回二维标记后不应残留散点层"
    assert module.ax.lines[0].get_marker() == "o"
