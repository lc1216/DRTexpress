"""鸢系列配色（代号鸢角色配色卡）：目录、色阶构建、下拉分组与 DRT/EIS 渲染。"""

import numpy as np
import pytest

from style.colors import (COLORMAP_CHOICES, YUAN_PALETTES, YUAN_SERIES_TITLE,
                          build_cmap, colormap_keys, is_custom_cmap,
                          is_yuan_colormap, yuan_colormap_name)

YUAN_COLORS = {key: colors for key, _name, colors in YUAN_PALETTES}


def _rgb(color):
    from matplotlib.colors import to_rgb

    return np.array(to_rgb(color))


def _hex_rgb(hex_color):
    return _rgb(hex_color)


def _write_eis_folder(work):
    work.mkdir(parents=True, exist_ok=True)
    freq = np.logspace(4, -1, 15)
    omega = 2.0 * np.pi * freq
    for index in range(3):
        radius = 300.0 + 80.0 * index
        z = 10.0 + radius / (1 + (1j * omega * (radius * 0.02)) ** 0.85)
        rows = ["Freq/Hz,Z1,Z2"] + [
            f"{f:.6g},{zi.real:.6g},{zi.imag:.6g}" for f, zi in zip(freq, z)]
        (work / f"EIS-p-{index + 1}.csv").write_text(
            chr(10).join(rows) + chr(10), encoding="utf-8")


def _write_drt_folder(work):
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 30)
    for index in range(5):
        gamma = 25.0 * np.exp(
            -0.5 * ((np.log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
        rows = ["Tau_s,Gamma_Ohm"] + [
            f"{t:.6g},{value:.6g}" for t, value in zip(tau, gamma)]
        (work / f"EIS-p-{index + 1}_drt.csv").write_text(
            chr(10).join(rows) + chr(10), encoding="utf-8")


# ---------------------------------------------------------------- 目录与构建
def test_yuan_series_has_16_palettes_listed_in_the_catalogue():
    assert len(YUAN_PALETTES) == 16, "16 张配色卡各对应一个可选方案（张辽有 3 色/5 色两版）"
    keys = colormap_keys()
    labels = [label for label, _ in COLORMAP_CHOICES]
    for key, name, colors in YUAN_PALETTES:
        assert key in keys
        assert key.startswith("yuan_")
        assert is_yuan_colormap(key)
        assert is_yuan_colormap("coolwarm") is False
        assert is_custom_cmap(key) is False
        assert yuan_colormap_name(key) == name
        assert len(colors) in (3, 5, 16), (name, len(colors))
        assert any(name in label for label in labels), name


@pytest.mark.parametrize("key", list(YUAN_COLORS))
def test_each_yuan_palette_keeps_the_card_order(key):
    colors = YUAN_COLORS[key]
    cmap = build_cmap(key)

    assert _rgb(cmap(0.0)) == pytest.approx(_hex_rgb(colors[0]), abs=0.01)
    assert _rgb(cmap(1.0)) == pytest.approx(_hex_rgb(colors[-1]), abs=0.01)
    # 16 色卡的中间色应落在第 9 个色块附近（按等间距插值）
    if len(colors) == 16:
        mid = cmap(8 / 15)
        assert _rgb(mid) == pytest.approx(_hex_rgb(colors[8]), abs=0.01)


def test_yuan_palette_supports_reverse_and_boundary_colours():
    plain = build_cmap("yuan_zhangfei")
    flipped = build_cmap("yuan_zhangfei", reverse=True)
    assert _rgb(flipped(0.0)) == pytest.approx(_rgb("#E49BAE"), abs=0.01)
    assert _rgb(flipped(1.0)) == pytest.approx(_rgb("#2F404B"), abs=0.01)

    marked = build_cmap("yuan_zhangfei", under="#000000", over="#FFFFFF")
    assert marked.get_under()[:3] == pytest.approx((0.0, 0.0, 0.0))
    assert marked.get_over()[:3] == pytest.approx((1.0, 1.0, 1.0))
    assert _rgb(marked(0.0)) == pytest.approx(_rgb("#2F404B"), abs=0.01)


def test_unknown_yuan_key_is_not_mistaken_for_a_builtin():
    assert is_yuan_colormap("yuan_does_not_exist") is False
    assert yuan_colormap_name("yuan_does_not_exist") is None


# ------------------------------------------------------------------ 界面
def test_colormap_dropdown_has_a_disabled_yuan_series_header(qapp):
    from PyQt6.QtCore import Qt

    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    dd = module.dd_cmap
    model = dd.model()

    def enabled(index):
        return bool(model.flags(model.index(index, 0)) & Qt.ItemFlag.ItemIsEnabled)

    header_index = next(
        i for i in range(dd.count()) if YUAN_SERIES_TITLE in dd.itemText(i))
    assert dd.itemData(header_index) is None
    assert not enabled(header_index), "分组标题只作标识，不能被选中"

    yuan_indices = [i for i in range(dd.count()) if is_yuan_colormap(dd.itemData(i))]
    assert len(yuan_indices) == 16
    assert all(i > header_index for i in yuan_indices)
    assert all(enabled(i) for i in yuan_indices)
    assert dd.findData("custom") > header_index

    # 选鸢系列不等于选自定义渐变：自定义按钮保持禁用
    dd.setCurrentIndex(dd.findData("yuan_liubao"))
    assert module._custom_cmap_selected() is False
    assert all(button.isEnabled() is False for button in module.btn_custom_colors)


# ------------------------------------------------------- DRT / EIS 渲染
@pytest.mark.parametrize("style_keyword", ["Plane Curve", "Nyquist Overlay", "3D Waterfall"])
def test_yuan_palette_colours_eis_views(qapp, tmp_workdir, style_keyword):
    from modules.drt_batch import ModDrtBatch

    work = tmp_workdir / "eis"
    _write_eis_folder(work)
    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if style_keyword in text))
    module.dd_cmap.setCurrentIndex(module.dd_cmap.findData("yuan_guonvwang"))
    logs = []
    module.log_ready.connect(logs.append)

    module._render_current_view()

    assert not any("绘图失败" in line for line in logs), logs
    colors = YUAN_COLORS["yuan_guonvwang"]
    lines = module.ax.get_lines()
    assert lines, f"{style_keyword} 应当画出曲线"
    assert _rgb(lines[0].get_color()) == pytest.approx(_hex_rgb(colors[0]), abs=0.02)
    assert _rgb(lines[-1].get_color()) == pytest.approx(_hex_rgb(colors[-1]), abs=0.02)


@pytest.mark.parametrize("style_keyword", ["Plane Curve", "2D Map", "Ridge Plot", "3D Relief"])
def test_yuan_palette_colours_drt_views(qapp, tmp_workdir, style_keyword):
    from modules.drt_batch import ModDrtBatch

    work = tmp_workdir / "drt"
    _write_drt_folder(work)
    module = ModDrtBatch()
    module.resize(1300, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if style_keyword in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    module.dd_cmap.setCurrentIndex(module.dd_cmap.findData("yuan_guonvwang"))
    logs = []
    module.log_ready.connect(logs.append)

    module._render_current_view()

    assert not any("绘图失败" in line for line in logs), logs
    colors = YUAN_COLORS["yuan_guonvwang"]
    first = _hex_rgb(colors[0])
    last = _hex_rgb(colors[-1])

    if style_keyword == "Plane Curve":
        lines = module.ax.get_lines()
        assert lines
        assert _rgb(lines[0].get_color()) == pytest.approx(first, abs=0.02)
        assert _rgb(lines[-1].get_color()) == pytest.approx(last, abs=0.02)
    elif style_keyword == "2D Map":
        contour = next(collection for collection in module.ax.collections
                       if hasattr(collection, "levels"))
        cmap = contour.get_cmap()
        assert _rgb(cmap(0.0)) == pytest.approx(first, abs=0.02)
        assert _rgb(cmap(1.0)) == pytest.approx(last, abs=0.02)
    elif style_keyword == "Ridge Plot":
        assert module._colorbar is not None, "山脉图应有层序号色条"
        cmap = module._colorbar.cmap
        assert _rgb(cmap(0.0)) == pytest.approx(first, abs=0.02)
        assert _rgb(cmap(1.0)) == pytest.approx(last, abs=0.02)
    else:  # 3D Relief：pcolormesh 曲面
        mesh = next(collection for collection in module.ax.collections
                    if hasattr(collection, "get_cmap"))
        cmap = mesh.get_cmap()
        assert _rgb(cmap(0.0)) == pytest.approx(first, abs=0.02)
        assert _rgb(cmap(1.0)) == pytest.approx(last, abs=0.02)
