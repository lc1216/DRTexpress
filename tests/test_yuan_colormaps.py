"""鸢系列配色（代号鸢角色配色卡）：目录、色阶构建、下拉分组与 DRT/EIS 渲染。"""

import numpy as np
import pytest

from style.colors import (COLORMAP_CHOICES, YUAN_CHOICE_KEY, YUAN_PALETTES,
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
def test_yuan_series_is_one_dropdown_entry_backed_by_39_palettes():
    assert len(YUAN_PALETTES) == 39, "原有 16 + 第二批 19 + 第三批 4（重复的诸葛瑾卡未收录）"
    keys = colormap_keys()
    labels = [label for label, _ in COLORMAP_CHOICES]
    assert YUAN_CHOICE_KEY in keys
    assert all(not key.startswith("yuan_") for key in keys), "配色卡不应直接展开在下拉里"
    assert len([label for label in labels if "鸢系列" in label]) == 1
    for key, name, colors in YUAN_PALETTES:
        assert key not in keys
        assert key.startswith("yuan_")
        assert is_yuan_colormap(key)
        assert is_yuan_colormap("coolwarm") is False
        assert is_custom_cmap(key) is False
        assert yuan_colormap_name(key) == name
        assert len(colors) in (3, 4, 5, 15, 16), (name, len(colors))


def test_yuan_palettes_are_unique_and_cover_the_new_cards():
    seen = {}
    for _key, name, colors in YUAN_PALETTES:
        signature = tuple(colors)
        assert signature not in seen, f"{name} 与 {seen[signature]} 配色重复"
        seen[signature] = name
    names = [name for _key, name, _colors in YUAN_PALETTES]
    for expected in ("陈登·泰王", "陈登", "唤星", "双蛇", "孔融", "满宠", "孙权",
                     "史子眇·赴烛", "史子眇", "荀攸", "甄宓", "钟繇", "诸葛诞",
                     "傅融（三色）", "傅融（十六色）", "孙策（四色）", "孙策（十六色）",
                     "袁基（五色）", "袁基（十六色）",
                     "刘辩", "左慈", "陈群", "陈应"):
        assert expected in names, expected
    assert names.count("诸葛瑾") == 1, "重复提交的诸葛瑾配色卡只保留一份"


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


def test_combined_yuan_entry_falls_back_to_the_first_palette():
    """防御：调用方若直接把组合项 "yuan" 传给 build_cmap，也应按第一张配色卡上色。"""
    combined = build_cmap(YUAN_CHOICE_KEY)
    first_colors = YUAN_COLORS[YUAN_PALETTES[0][0]]
    assert _rgb(combined(0.0)) == pytest.approx(_hex_rgb(first_colors[0]), abs=0.01)
    assert _rgb(combined(1.0)) == pytest.approx(_hex_rgb(first_colors[-1]), abs=0.01)


# ------------------------------------------------------------------ 界面
def test_colormap_dropdown_has_only_one_yuan_entry(qapp):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    dd = module.dd_cmap
    keys = [dd.itemData(i) for i in range(dd.count())]

    assert keys.count(YUAN_CHOICE_KEY) == 1
    assert not any(str(key).startswith("yuan_") for key in keys if key)
    assert not any("鸢·" in dd.itemText(i) for i in range(dd.count())), \
        "16 张配色卡不应直接列在下拉里"
    yuan_index = dd.findData(YUAN_CHOICE_KEY)
    assert yuan_index >= 0 and "鸢系列" in dd.itemText(yuan_index)


def test_clicking_yuan_entry_opens_the_chooser_and_cancel_reverts(qapp, monkeypatch):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    dd = module.dd_cmap
    yuan_index = dd.findData(YUAN_CHOICE_KEY)
    previous = dd.currentIndex()
    calls = []
    monkeypatch.setattr(module, "_open_yuan_palette_dialog",
                        lambda: calls.append(1))

    dd.setCurrentIndex(yuan_index)
    dd.activated.emit(yuan_index)          # 模拟用户点击"鸢系列"

    assert calls == [1], "点击鸢系列应弹出配色选择窗"
    assert dd.currentIndex() == previous, "没选配色就关窗，应回到点击前的色阶"


def test_choosing_a_yuan_palette_sets_effective_cmap_and_label(qapp):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    dd = module.dd_cmap
    dd.setCurrentIndex(dd.findData(YUAN_CHOICE_KEY))

    module._choose_yuan_palette("yuan_liubao")

    assert module._yuan_key == "yuan_liubao"
    assert dd.currentData() == YUAN_CHOICE_KEY
    assert "刘豹" in dd.itemText(dd.findData(YUAN_CHOICE_KEY))
    assert module._effective_colormap_key() == "yuan_liubao"
    assert module._custom_cmap_selected() is False
    assert all(button.isEnabled() is False for button in module.btn_custom_colors)


def test_clicking_yuan_again_after_choice_reopens_without_reverting(qapp, monkeypatch):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    module._choose_yuan_palette("yuan_liubao")
    dd = module.dd_cmap
    yuan_index = dd.findData(YUAN_CHOICE_KEY)
    calls = []
    monkeypatch.setattr(module, "_open_yuan_palette_dialog",
                        lambda: calls.append(1))

    dd.activated.emit(yuan_index)           # 再次点击当前已选的鸢系列入口

    assert calls == [1], "再次点击应能重新打开配色选择窗"
    assert dd.currentIndex() == yuan_index
    assert module._yuan_key == "yuan_liubao", "取消重选不应改掉已生效的配色"


def test_yuan_chooser_dialog_has_preview_buttons_that_apply_on_click(qapp):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    assert len(module._yuan_buttons) == len(YUAN_PALETTES)
    for key, name, _colors in YUAN_PALETTES:
        button = module._yuan_buttons[key]
        assert name in button.text()
        assert not button.icon().isNull(), f"{name} 应带色带预览"
        assert "text-align: left" in button.styleSheet(), "色带预览应靠按钮左侧对齐"

    module._yuan_buttons["yuan_guonvwang"].click()

    assert module._yuan_key == "yuan_guonvwang"
    assert module._effective_colormap_key() == "yuan_guonvwang"
    label = module.dd_cmap.itemText(module.dd_cmap.findData(YUAN_CHOICE_KEY))
    assert "郭女王" in label


def test_choosing_palette_does_not_close_the_chooser(qapp):
    from PyQt6.QtWidgets import QDialogButtonBox

    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    dialog = module._yuan_palette_dialog
    dialog.show()
    qapp.processEvents()

    module._yuan_buttons["yuan_liubao"].click()
    qapp.processEvents()

    assert module._yuan_key == "yuan_liubao"
    assert dialog.isVisible(), "选完配色后窗口应保持打开，等用户自己点 Close"

    # 再选另一个配色也不关闭
    module._yuan_buttons["yuan_fazheng"].click()
    qapp.processEvents()
    assert module._yuan_key == "yuan_fazheng"
    assert dialog.isVisible()

    close_button = dialog.findChild(QDialogButtonBox).button(
        QDialogButtonBox.StandardButton.Close)
    close_button.click()
    qapp.processEvents()
    assert not dialog.isVisible(), "点击 Close 后才退出鸢系列窗口"


def test_choosing_palette_in_activated_flow_keeps_the_selection(qapp, monkeypatch):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    dd = module.dd_cmap
    yuan_index = dd.findData(YUAN_CHOICE_KEY)
    monkeypatch.setattr(
        module, "_open_yuan_palette_dialog",
        lambda: module._choose_yuan_palette("yuan_guonvwang"))

    dd.setCurrentIndex(yuan_index)
    dd.activated.emit(yuan_index)

    assert dd.currentData() == YUAN_CHOICE_KEY, "选了配色就不应回退到原色阶"
    assert module._yuan_key == "yuan_guonvwang"
    assert "郭女王" in dd.itemText(yuan_index)


def test_yuan_palette_survives_view_settings_roundtrip(qapp):
    from modules.drt_batch import ModDrtBatch

    source = ModDrtBatch()
    source._choose_yuan_palette("yuan_fazheng")
    saved = source.collect_view_settings()
    assert saved["dd_cmap"] == YUAN_CHOICE_KEY
    assert saved["yuan_palette"] == "yuan_fazheng"

    target = ModDrtBatch()
    target.apply_view_settings(saved)

    assert target.dd_cmap.currentData() == YUAN_CHOICE_KEY
    assert target._effective_colormap_key() == "yuan_fazheng"
    assert "法正" in target.dd_cmap.itemText(target.dd_cmap.findData(YUAN_CHOICE_KEY))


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
    module._choose_yuan_palette("yuan_guonvwang")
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
    module._choose_yuan_palette("yuan_guonvwang")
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
