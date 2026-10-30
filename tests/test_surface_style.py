"""新渲染风格：3D Surface（三维曲面）。

用户给了参考图（时间–角度–强度的立体曲面），指出上一版"平滑色彩面"与 2D Map 重复。
最终实现用 `plot_surface` + 光照 + 正交投影，与 2D Map 的本质区别是**有立体起伏与光影**。

历史教训（写在这里防止再走回头路）：
1. 第一版做成真三维，但没 `fig.clear()`，3D 轴与已有的 2D 轴**叠加**；
2. 改为二维 gouraud 插值（"平滑色彩面"）→ 用户指出**与 2D Map 重复**；
3. 又试 `LightSource` 山体阴影 → 这组数据上光影几乎看不出来；
4. 最终回到 3D 曲面，并把 `view_init`/`set_box_aspect` 放到 `_apply_scientific_grid`
   **之后**（它内部会用 Ratio 覆盖纵横比），y 轴含义写进标题（投影标签易被裁）。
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


def _select(module, keyword):
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if keyword in text))


def test_style_catalogue_has_3d_surface_and_no_smooth_map(qapp):
    module = ModDrtBatch()
    module.dd_panel_view.setCurrentText("DRT Results Overlay")

    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]

    assert any("3D Surface" in text for text in styles), styles
    assert not any("Smooth Map" in text for text in styles), "重复的风格已移除"


def test_3d_surface_renders_a_projected_surface(qapp, tmp_workdir):
    module = _module(tmp_workdir)
    _select(module, "3D Surface")

    module._render_current_view()

    assert module.ax.name == "3d", "应当是三维坐标系"
    assert module.ax.get_title().startswith("DRT 3D Surface")
    surface = module.ax.collections[0]
    assert type(surface).__name__ == "Poly3DCollection"
    assert getattr(surface, "get_cmap", lambda: None)() is not None


def test_3d_surface_has_real_relief(qapp, tmp_workdir):
    """关键区别：曲面必须有起伏（不是 2D Map 那种平铺色块）。"""
    module = _module(tmp_workdir)
    _select(module, "3D Surface")

    module._render_current_view()

    surface = module.ax.collections[0]
    heights = np.asarray(surface.get_array() if surface.get_array() is not None else [])
    assert heights.size > 0
    assert float(heights.max() - heights.min()) > 1.0, "强度应有明显变化"


def test_3d_surface_has_a_colorbar(qapp, tmp_workdir):
    module = _module(tmp_workdir)
    _select(module, "3D Surface")

    module._render_current_view()

    assert module._colorbar is not None
    assert module._colorbar.ax.get_ylabel() == "Gamma_Ohm"


def test_3d_surface_follows_the_voltage_axis(qapp, tmp_workdir):
    module = _module(tmp_workdir)
    _select(module, "3D Surface")
    module.cb_axis_voltage.setChecked(True)

    module._render_current_view()

    labels = [text.get_text() for text in module.ax.get_yticklabels()]
    assert labels == ["1.5", "4.3", "1.5"], labels
    assert "Potential" in module.ax.get_title()


def test_2d_map_is_still_a_flat_contour(qapp, tmp_workdir):
    """两个风格必须能区分开：2D Map 仍在普通 2D 坐标系里画等值线。"""
    module = _module(tmp_workdir)
    _select(module, "2D Map")

    module._render_current_view()

    assert module.ax.name != "3d"
    assert type(module.ax.collections[0]).__name__ == "QuadContourSet"
