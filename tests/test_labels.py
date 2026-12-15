"""轴标签 / 颜色条标签：内容（含上下标 mathtext）、字号、显隐。

用户要求：
1. 横轴/纵轴标签的**字体大小可单独控制**；
2. 可**手动输入标签内容**，包括**上下标**；
3. 每个轴用**一个控件**（按钮）打开标签设置窗，分别放在 X Axis / Y Axis 里；
4. 颜色条标签同样处理（一个标签控件）。
"""

import matplotlib
import pytest

matplotlib.use("Agg")

from matplotlib.figure import Figure

from modules.drt_batch import ModDrtBatch
from style.axes import TextStyle, apply_text_and_frame
from style.labels import (
    LabelSpec,
    apply_axis_label,
    apply_colorbar_label,
    validate_mathtext,
)


def _axes():
    axes = Figure().add_subplot(111)
    axes.set_xlabel("auto x")
    axes.set_ylabel("auto y")
    return axes


# ---------------------------------------------------------------- 校验
def test_mathtext_validation_catches_unbalanced_dollar():
    assert validate_mathtext("Tau (s)") == (True, "")
    assert validate_mathtext("$H_2O$") == (True, "")
    ok, message = validate_mathtext("$H_2O")
    assert ok is False and "$" in message


def test_mathtext_validation_rejects_empty_formula():
    ok, _ = validate_mathtext("$$")
    assert ok is False


def test_label_spec_describe():
    assert "自动" in LabelSpec().describe()
    spec = LabelSpec(text="$\\tau$ (s)", size=13.0, visible=True)
    assert "$\\tau$" in spec.describe() and "13" in spec.describe()
    assert "隐藏" in LabelSpec(visible=False).describe()


# ---------------------------------------------------------------- 轴标签
def test_axis_label_text_and_size_are_applied_per_axis():
    axes = _axes()

    apply_axis_label(axes, "x", LabelSpec(text="$\\tau$ (s)", size=14.0))
    apply_axis_label(axes, "y", LabelSpec(text="Potential (V)", size=9.0))

    assert axes.get_xlabel() == "$\\tau$ (s)"
    assert axes.get_ylabel() == "Potential (V)"
    assert axes.xaxis.label.get_fontsize() == pytest.approx(14.0)
    assert axes.yaxis.label.get_fontsize() == pytest.approx(9.0)


def test_axis_label_none_text_keeps_the_automatic_label():
    axes = _axes()

    apply_axis_label(axes, "x", LabelSpec(text=None, size=12.0))

    assert axes.get_xlabel() == "auto x", "不填内容时应沿用自动标签"
    assert axes.xaxis.label.get_fontsize() == pytest.approx(12.0)


def test_axis_label_can_be_hidden():
    axes = _axes()

    apply_axis_label(axes, "y", LabelSpec(visible=False))

    assert axes.yaxis.label.get_visible() is False


def test_label_family_is_independent_per_axis():
    """用户要求：横轴标签与纵轴标签的**字体种类**可以分别单独控制。"""
    axes = _axes()

    apply_text_and_frame(
        axes,
        TextStyle(x_label_family="Times New Roman", y_label_family="DejaVu Sans"))

    assert axes.xaxis.label.get_fontfamily() == ["Times New Roman"]
    assert axes.yaxis.label.get_fontfamily() == ["DejaVu Sans"]


def test_label_family_falls_back_to_the_global_font():
    axes = _axes()

    apply_text_and_frame(axes, TextStyle(family="Times New Roman"))

    assert axes.xaxis.label.get_fontfamily() == ["Times New Roman"]
    assert axes.yaxis.label.get_fontfamily() == ["Times New Roman"]


def test_unbalanced_mathtext_does_not_crash_the_render():
    """`$` 不成对时 matplotlib 会抛异常；这里应退化成纯文本而不是崩。"""
    axes = _axes()

    apply_axis_label(axes, "x", LabelSpec(text="$broken"))

    assert axes.get_xlabel() == "$broken"


def test_apply_axis_label_rejects_unknown_axis():
    with pytest.raises(ValueError):
        apply_axis_label(_axes(), "z", LabelSpec(text="x"))


# ---------------------------------------------------------------- 颜色条标签
def _colorbar():
    fig = Figure(figsize=(4.0, 3.0))
    ax = fig.add_subplot(111)
    mesh = ax.pcolormesh([[0.0, 1.0], [2.0, 3.0]], vmin=0.0, vmax=3.0)
    return fig.colorbar(mesh, ax=ax)


def test_colorbar_label_text_size_and_visibility():
    cbar = _colorbar()

    apply_colorbar_label(cbar, LabelSpec(text="$G(\\tau)$ Ohm", size=13.0))
    assert cbar.ax.get_ylabel() == "$G(\\tau)$ Ohm"
    assert cbar.ax.yaxis.label.get_fontsize() == pytest.approx(13.0)

    apply_colorbar_label(cbar, LabelSpec(visible=False))
    assert cbar.ax.yaxis.label.get_visible() is False


# ---------------------------------------------------------------- 界面
def test_label_buttons_exist_in_the_right_dialogs(qapp):
    module = ModDrtBatch()

    for name in ("btn_xlabel", "btn_ylabel", "btn_cbar_label"):
        assert hasattr(module, name), name

    assert module.btn_xlabel.parentWidget() is module._x_axis_dialog
    assert module.btn_ylabel.parentWidget() is module._y_axis_dialog
    assert module.btn_cbar_label.parentWidget() is module._colorbar_dialog


def test_label_dialogs_have_text_size_and_visibility(qapp):
    module = ModDrtBatch()

    for prefix in ("x", "y"):
        assert hasattr(module, f"edit_{prefix}label")
        assert hasattr(module, f"spin_{prefix}label_size")
        assert hasattr(module, f"cb_show_{prefix}label")

    assert hasattr(module, "edit_cbar_label")
    assert hasattr(module, "spin_cbar_label_size")
    assert module.edit_xlabel.text() == "", "默认留空 = 沿用自动标签"


def test_label_specs_reflect_the_controls(qapp):
    module = ModDrtBatch()
    module.edit_xlabel.setText("$\\tau$ (s)")
    module.spin_xlabel_size.setValue(15.0)
    module.edit_ylabel.setText("Potential (V)")
    module.spin_ylabel_size.setValue(9.0)

    x_spec = module._label_spec("x")
    y_spec = module._label_spec("y")

    assert x_spec.text == "$\\tau$ (s)" and x_spec.size == pytest.approx(15.0)
    assert y_spec.text == "Potential (V)" and y_spec.size == pytest.approx(9.0)


def test_rendering_applies_custom_labels(qapp, tmp_workdir):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = __import__("numpy").logspace(-5, 2, 30)
    for index in range(4):
        gamma = 25.0 * __import__("numpy").exp(
            -0.5 * ((__import__("numpy").log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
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
    module.edit_xlabel.setText("$\\tau$ (s)")
    module.spin_xlabel_size.setValue(16.0)
    module.edit_ylabel.setText("Potential (V vs. Na)")
    module.spin_ylabel_size.setValue(9.0)
    family = module.dd_xlabel_font.itemText(0)
    module.dd_xlabel_font.setCurrentText(family)

    module._render_current_view()

    assert module.ax.get_xlabel() == "$\\tau$ (s)"
    assert module.ax.get_ylabel() == "Potential (V vs. Na)"
    assert module.ax.xaxis.label.get_fontsize() == pytest.approx(16.0)
    assert module.ax.yaxis.label.get_fontsize() == pytest.approx(9.0)
    # 不止控件/配置对象生效：画面上的标签字体确实换成所选字体
    assert module.ax.xaxis.label.get_fontfamily() == [family]

    module.cb_show_ylabel.setChecked(False)
    module._render_current_view()
    assert module.ax.yaxis.label.get_visible() is False
