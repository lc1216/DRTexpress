"""Ridge/Smooth 风格之外新增的"平滑色彩面"（Smooth Map）。

用户给了参考图（时间-角度-强度 的连续渐变面），要求在 Render Style 里增加这种风格。
实现用 `pcolormesh(shading='gouraud')` —— 连续插值的色场，而不是分层的 contourf，
也不是真三维曲面（试过 3D，观感与参考图不符且易与 2D 轴叠加）。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch


def _drt_dir(tmp_workdir, count=10):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-4, 2, 50)
    for index in range(count):
        peak = (25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.12 * index) / 0.55) ** 2)
                + 3.0 * np.exp(-0.5 * ((np.log(tau) - 1) / 0.5) ** 2) + 1.0)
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


def _select_style(module, keyword):
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if keyword in text))


def test_smooth_map_is_offered_in_the_render_styles(qapp):
    module = ModDrtBatch()
    module.dd_panel_view.setCurrentText("DRT Results Overlay")

    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]

    assert any("Smooth Map" in text for text in styles), styles


def test_smooth_map_renders_a_gouraud_mesh(qapp, tmp_workdir):
    module = _module(tmp_workdir)
    _select_style(module, "Smooth Map")

    module._render_current_view()

    assert module.ax.get_title() == "DRT Smooth Surface Map"
    mesh = module.ax.collections[0]
    # gouraud 插值的 pcolormesh 仍然是 QuadMesh，但数据在顶点上
    assert type(mesh).__name__ == "QuadMesh"
    assert mesh.get_cmap() is not None
    assert module._colorbar is not None, "应当有颜色条"


def test_smooth_map_uses_the_configured_colormap_and_range(qapp, tmp_workdir):
    module = _module(tmp_workdir)
    _select_style(module, "Smooth Map")
    module.dd_cmap.setCurrentIndex(1)          # Jet
    module.cb_cbar_manual.setChecked(True)
    module.spin_cbar_min.setValue(0.0)
    module.spin_cbar_max.setValue(20.0)

    module._render_current_view()

    assert module._colorbar.vmin == pytest.approx(0.0)
    assert module._colorbar.vmax == pytest.approx(20.0)


def test_smooth_map_follows_the_voltage_axis(qapp, tmp_workdir):
    module = _module(tmp_workdir)
    _select_style(module, "Smooth Map")
    module.cb_axis_voltage.setChecked(True)

    module._render_current_view()

    assert module.ax.get_ylabel() == "Potential (V)"
    labels = [text.get_text() for text in module.ax.get_yticklabels()]
    assert labels == ["1.5", "4.3", "1.5"], labels
