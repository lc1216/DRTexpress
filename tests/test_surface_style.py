"""新渲染风格：3D Relief（立体阴影面）。

用户给了参考图（时间–角度–强度的立体曲面），并在两轮反馈中明确：
1. 上一版"平滑色彩面"与 2D Map 重复；
2. 三维轴版本**没有边框**，而且**不想要三维拖动**。

最终实现：**普通二维坐标 + LightSource.shade_rgb 山体阴影**。
- 有完整矩形边框（不隐藏 spines）；
- 不可拖动（不是 3D axes）；
- 光影来自高度场，所以有立体感但不改变色标语义。

历史教训（防止再走回头路）：
- 真 3D `plot_surface` → 用户明确"不希望三维拖动"，且隐藏面板后**丢了边框**；
- 纯 `pcolormesh(gouraud)` → 与 2D Map 重复；
- `LightSource` 上光影时必须放大 `vert_exag`，否则平滑数据上几乎看不出来。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch


def _drt_dir(tmp_workdir, count=12):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-6, 2, 80)
    for index in range(count):
        peak = (300.0 * np.exp(-0.5 * ((np.log10(tau) + 1.2 - 0.05 * index) / 0.25) ** 2)
                + 120.0 * np.exp(-0.5 * ((np.log10(tau) - 0.6) / 0.3) ** 2) + 40.0)
        rows = ["Tau_s,Gamma_Ohm"] + [
            f"{t:.6g},{value:.6g}" for t, value in zip(tau, peak)]
        (work / f"EIS-p-{index + 1}_drt.csv").write_text(chr(10).join(rows) + chr(10),
                                                         encoding="utf-8")
    return work


def _module(tmp_workdir):
    work = _drt_dir(tmp_workdir)
    module = ModDrtBatch()
    module.resize(1300, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    return module


def _select(module, keyword):
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if keyword in text))


def test_style_catalogue_has_relief_and_not_the_old_ones(qapp):
    module = ModDrtBatch()
    module.dd_panel_view.setCurrentText("DRT Results Overlay")

    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]

    assert any("3D Relief" in text for text in styles), styles
    assert not any("Smooth Map" in text for text in styles)
    assert not any("3D Surface" in text for text in styles)


def test_relief_is_a_plain_2d_axes_with_a_full_frame(qapp, tmp_workdir):
    """用户明确：要边框、不要三维拖动。"""
    module = _module(tmp_workdir)
    _select(module, "3D Relief")

    module._render_current_view()

    assert module.ax.name != "3d", "不应是 3D 轴（那条轴可以拖动旋转）"
    for side in ("top", "right", "bottom", "left"):
        assert module.ax.spines[side].get_visible() is True, f"{side} 边框应可见"


def test_relief_colours_only_the_surface_not_the_area_below(qapp, tmp_workdir):
    """用户要求：**曲线下面不填充，只是曲面着色**。

    实现方式：把曲面几何（基线 + γ）交给 pcolormesh，并把低强度单元掩掉。
    因此断言两点：
    1. 是一张 QuadMesh（曲面），不是 imshow 的整幅位图；
    2. 数据里**存在被掩码的单元** —— 证明低强度处留白，而不是填到基线。
    """
    module = _module(tmp_workdir)
    _select(module, "3D Relief")

    module._render_current_view()

    assert module.ax.get_title() == "DRT 3D Relief Surface"
    assert module.ax.name != "3d"
    mesh = module.ax.collections[0]
    assert type(mesh).__name__ == "QuadMesh"
    data = np.ma.asarray(mesh.get_array())
    assert np.ma.is_masked(data), "应当有被掩码（留白）的单元"
    masked_ratio = float(np.ma.getmaskarray(data).mean())
    assert 0.0 < masked_ratio < 0.98, f"留白比例异常：{masked_ratio:.2%}"


def test_relief_is_not_squeezed_by_equal_aspect(qapp, tmp_workdir):
    """回归：等比例坐标曾把画框压成细条（x 跨多个数量级、y 跨几十行）。"""
    module = _module(tmp_workdir)
    _select(module, "3D Relief")
    module.cb_equal_aspect.setChecked(True)

    module._render_current_view()

    assert module.ax.get_aspect() == "auto"
    assert module.ax.get_position().width > 0.4, "画框不应被压成细条"


def test_relief_has_colorbar_and_voltage_ticks(qapp, tmp_workdir):
    module = _module(tmp_workdir)
    _select(module, "3D Relief")
    module.cb_axis_voltage.setChecked(True)

    module._render_current_view()

    assert module._colorbar is not None
    assert module._colorbar.ax.get_ylabel() == "Gamma_Ohm"
    labels = [text.get_text() for text in module.ax.get_yticklabels()]
    assert labels == ["1.5", "4.3", "1.5"], labels


def test_2d_map_is_still_a_contour_plot(qapp, tmp_workdir):
    """与 2D Map 必须能区分：那边仍是等值线，这边是带光影的位图。"""
    module = _module(tmp_workdir)
    _select(module, "2D Map")

    module._render_current_view()

    assert type(module.ax.collections[0]).__name__ == "QuadContourSet"
    assert len(module.ax.images) == 0


def test_relief_voltage_ticks_span_the_axis(qapp, tmp_workdir):
    """回归：电压刻度曾按"行号"来设，而这条轴的坐标是"层基线 + γ"，

    于是 0/12/24 三个刻度全挤在 0~1000 的轴底部（用户看到标签叠在一起）。
    现在刻度落在**基线**上：行号 × 层间距。
    """
    module = _module(tmp_workdir)
    _select(module, "3D Relief")
    module.cb_axis_voltage.setChecked(True)

    module._render_current_view()

    labels = [text.get_text() for text in module.ax.get_yticklabels()]
    assert labels == ["1.5", "4.3", "1.5"], labels
    ticks = [float(value) for value in module.ax.get_yticks()]
    y_low, y_high = module.ax.get_ylim()
    assert len(ticks) == 3
    assert ticks[0] == pytest.approx(0.0, abs=1e-6)
    # 中间与顶部刻度应当明显分开（旧实现里它们几乎重合在底部）
    assert ticks[1] - ticks[0] > 0.2 * (y_high - y_low)
    assert ticks[2] - ticks[1] > 0.2 * (y_high - y_low)
