"""自定义渐变：双色（两端）与三色（两端 + 中间）。

用户要求："对 Coolwarm 增加两个模式，双色渐变，和三色渐变。双色渐变可以选择两种颜色
作为颜色bar的两端，三色渐变则是选择三种颜色，分别在两端和中间。"
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch
from style.colors import (
    COLORMAP_CHOICES,
    DEFAULT_CUSTOM_COLORS,
    build_cmap,
    colormap_keys,
    is_custom_cmap,
    resolve_custom_colors,
)
from style.curves import sequence_colors

RED = "#ff0000"
GREEN = "#00ff00"
BLUE = "#0000ff"


def _rgba(color) -> tuple:
    return tuple(round(float(value), 2) for value in color[:3])


# ---------------------------------------------------------------- 纯逻辑
def test_catalogue_offers_one_custom_entry_with_legacy_aliases():
    keys = colormap_keys()
    labels = [label for label, _ in COLORMAP_CHOICES]

    assert "custom" in keys, "双色/三色合并成一个 custom 条目"
    assert any("自定义渐变" in label for label in labels)
    # 旧键仍是别名（老配置/脚本不会因此失效）
    assert is_custom_cmap("custom") and is_custom_cmap("custom2") and is_custom_cmap("custom3")
    assert is_custom_cmap("coolwarm") is False


def test_two_colour_gradient_uses_the_two_ends():
    cmap = build_cmap("custom", colors=(RED, BLUE))

    assert _rgba(cmap(0.0)) == pytest.approx((1.0, 0.0, 0.0))
    assert _rgba(cmap(1.0)) == pytest.approx((0.0, 0.0, 1.0))
    middle = _rgba(cmap(0.5))
    assert 0.3 < middle[0] < 0.7 and 0.3 < middle[2] < 0.7, middle


def test_three_colour_gradient_uses_both_ends_and_the_middle():
    cmap = build_cmap("custom", colors=(RED, GREEN, BLUE))

    assert _rgba(cmap(0.0)) == pytest.approx((1.0, 0.0, 0.0))
    assert _rgba(cmap(0.5)) == pytest.approx((0.0, 1.0, 0.0))
    assert _rgba(cmap(1.0)) == pytest.approx((0.0, 0.0, 1.0))


def test_bad_colour_falls_back_to_defaults_instead_of_crashing():
    resolved = resolve_custom_colors(("not-a-colour", None))

    assert len(resolved) == 3
    assert resolved[0] is not None and resolved[2] is not None
    # 默认值本身是合法颜色
    assert all(resolve_custom_colors((value,))[0] is not None for value in DEFAULT_CUSTOM_COLORS)


def test_sequence_colours_follow_the_custom_gradient():
    colors = sequence_colors(3, "custom", colors=(RED, GREEN, BLUE))

    assert _rgba(colors[0]) == pytest.approx((1.0, 0.0, 0.0))
    assert _rgba(colors[1]) == pytest.approx((0.0, 1.0, 0.0))
    assert _rgba(colors[2]) == pytest.approx((0.0, 0.0, 1.0))


def test_under_over_still_apply_to_custom_gradients():
    cmap = build_cmap("custom", under="#000000", over="#ffffff", colors=(RED, BLUE))

    assert _rgba(cmap.get_under()) == pytest.approx((0.0, 0.0, 0.0))
    assert _rgba(cmap.get_over()) == pytest.approx((1.0, 1.0, 1.0))


# ---------------------------------------------------------------- 界面
def test_colormap_dropdown_has_one_custom_entry(qapp):
    module = ModDrtBatch()

    keys = [module.dd_cmap.itemData(i) for i in range(module.dd_cmap.count())]
    assert "custom" in keys
    assert "custom2" not in keys and "custom3" not in keys, "两个旧条目应合并成一个"
    assert module.dd_cmap.findData("custom") >= 0


def test_colour_buttons_follow_mode_and_selection(qapp):
    module = ModDrtBatch()

    assert len(module.btn_custom_colors) == 3
    assert all(button.isEnabled() is False for button in module.btn_custom_colors)

    module.dd_cmap.setCurrentIndex(module.dd_cmap.findData("custom"))
    module.rb_custom_two.setChecked(True)
    module._refresh_custom_color_buttons()
    assert [button.isEnabled() for button in module.btn_custom_colors] == [True, True, False]

    module.rb_custom_three.setChecked(True)
    module._refresh_custom_color_buttons()
    assert all(button.isEnabled() for button in module.btn_custom_colors)


def test_colour_argument_semantics(qapp):
    module = ModDrtBatch()

    assert module._custom_colors_arg() is None, "普通色阶不传自定义颜色"

    module.dd_cmap.setCurrentIndex(module.dd_cmap.findData("custom"))
    module._custom_mode = "two"
    assert len(module._custom_colors_arg()) == 2

    module._custom_mode = "three"
    assert len(module._custom_colors_arg()) == 3


def test_rendering_uses_the_custom_gradient(qapp, tmp_workdir):
    work = tmp_workdir / "eis"
    work.mkdir(parents=True, exist_ok=True)
    freq = np.logspace(4, -1, 15)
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
    module.dd_cmap.setCurrentIndex(module.dd_cmap.findData("custom"))
    module._custom_mode = "three"
    module._custom_colors = [RED, GREEN, BLUE]
    module._refresh_custom_color_buttons()

    module._render_current_view()

    first = module.ax.lines[0].get_color()
    last = module.ax.lines[-1].get_color()
    assert _rgba(first) == pytest.approx((1.0, 0.0, 0.0), abs=0.05)
    assert _rgba(last) == pytest.approx((0.0, 0.0, 1.0), abs=0.05)


def test_2d_map_also_uses_the_custom_gradient(qapp, tmp_workdir):
    """回归：2D 热图的色阶走 `_color_limits_for` → `color_limits` 这条路。

    曾经漏了把 `colors` 传下去，于是"设了双色渐变但 2D 图还是旧颜色"（用户报告）。
    """
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 30)
    for index in range(5):
        gamma = 25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
        rows = ["Tau_s,Gamma_Ohm"] + [
            f"{t:.6g},{value:.6g}" for t, value in zip(tau, gamma)]
        (work / f"EIS-p-{index + 1}_drt.csv").write_text(chr(10).join(rows) + chr(10),
                                                         encoding="utf-8")

    module = ModDrtBatch()
    module.resize(1300, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "2D Map" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    module.dd_cmap.setCurrentIndex(module.dd_cmap.findData("custom"))
    module._custom_mode = "two"
    module._custom_colors = ["#00FFFF", "#FF00FF", "#F2F2F2"]
    module._refresh_custom_color_buttons()

    module._render_current_view()

    quad_mesh = module.ax.collections[0]
    cmap = quad_mesh.get_cmap()
    assert getattr(cmap, "name", "") == "custom", "2D 热图应当用自定义渐变"
    assert _rgba(cmap(0.0)) == pytest.approx((0.0, 1.0, 1.0), abs=0.02)   # 青
    assert _rgba(cmap(1.0)) == pytest.approx((1.0, 0.0, 1.0), abs=0.02)   # 品红


# ---------------------------------------------------------------- 反转配色
def test_reverse_swaps_the_two_ends():
    normal = build_cmap("coolwarm")
    flipped = build_cmap("coolwarm", reverse=True)

    assert _rgba(flipped(0.0)) == pytest.approx(_rgba(normal(1.0)), abs=0.02)
    assert _rgba(flipped(1.0)) == pytest.approx(_rgba(normal(0.0)), abs=0.02)


def test_reverse_is_ignored_for_custom_gradients():
    """自定义渐变的颜色顺序由用户指定，反转对它没有意义（界面也会禁用开关）。"""
    plain = build_cmap("custom", colors=(RED, BLUE))
    with_reverse = build_cmap("custom", colors=(RED, BLUE), reverse=True)

    assert _rgba(with_reverse(0.0)) == pytest.approx(_rgba(plain(0.0)), abs=0.02)
    assert _rgba(with_reverse(1.0)) == pytest.approx(_rgba(plain(1.0)), abs=0.02)


def test_reverse_reaches_color_limits_and_sequences():
    from style.colors import color_limits
    from style.curves import sequence_colors

    limits = color_limits([0.0, 10.0], "coolwarm", reverse=True)
    assert _rgba(limits.cmap(0.0)) == pytest.approx(_rgba(build_cmap("coolwarm")(1.0)), abs=0.02)

    colors = sequence_colors(3, "coolwarm", reverse=True)
    assert _rgba(colors[0]) == pytest.approx(_rgba(build_cmap("coolwarm")(1.0)), abs=0.02)


def test_reverse_switch_exists_and_disables_for_custom(qapp):
    module = ModDrtBatch()

    assert hasattr(module, "cb_reverse_cmap")
    assert module.cb_reverse_cmap.isChecked() is False, "默认不反转"

    module.dd_cmap.setCurrentIndex(module.dd_cmap.findData("custom"))
    assert module.cb_reverse_cmap.isEnabled() is False, "自定义渐变时反转无意义，应禁用"
    assert module._cmap_reverse() is False

    module.dd_cmap.setCurrentIndex(0)
    assert module.cb_reverse_cmap.isEnabled() is True
    module.cb_reverse_cmap.setChecked(True)
    assert module._cmap_reverse() is True


def test_rendered_map_honours_the_reverse_switch(qapp, tmp_workdir):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 30)
    for index in range(5):
        gamma = (25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0) * 10
        rows = ["Tau_s,Gamma_Ohm"] + [
            f"{t:.6g},{value:.6g}" for t, value in zip(tau, gamma)]
        (work / f"EIS-p-{index + 1}_drt.csv").write_text(chr(10).join(rows) + chr(10),
                                                         encoding="utf-8")

    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "2D Map" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    module.dd_cmap.setCurrentIndex(0)
    module.cb_reverse_cmap.setChecked(True)

    module._render_current_view()

    cmap = module.ax.collections[0].get_cmap()
    straight = build_cmap(module.dd_cmap.currentData())
    assert _rgba(cmap(0.0)) == pytest.approx(_rgba(straight(1.0)), abs=0.02)
