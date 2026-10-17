"""批量叠加的坐标比例：修"每条 EIS 线在纵轴明显拉得更开"。

用户报告：同一批数据的 Nyquist 叠加看起来被竖向拉长。
根因：画框形状由 `Ratio (H:W)` 决定。数据 x 跨 4000、y 跨 1400 而画框 3:4 时，
纵向放大倍率 ≈ 4000×0.75/1400 ≈ 2.1 倍 —— 弧自然被拉长。
修法：加"等比例坐标"开关（默认开），**仅在 2D 且两轴都是线性**时强制 1 Ω 横 = 1 Ω 纵；
对数轴（DRT 的 γ–τ、或 X=Frequency）不受影响，仍按 Ratio。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch


def _write_eis(path, real, imag):
    freq = np.logspace(4, -1, real.size)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("Freq/Hz,Z'/ohm,Z''/ohm\n")
        for f, re_part, im_part in zip(freq, real, imag):
            handle.write(f"{f:.6g},{re_part:.6g},{im_part:.6g}\n")


def _prepared(tmp_workdir, count=2):
    work = tmp_workdir / "eis"
    work.mkdir(parents=True, exist_ok=True)
    theta = np.linspace(0.02, 0.98, 40) * np.pi
    for index in range(count):
        radius = 900.0 + 100.0 * index
        _write_eis(work / f"EIS-p-{index + 1}.csv",
                   radius * (1.0 - np.cos(theta)), -radius * np.sin(theta))
    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    module.dd_render_style.setCurrentText("Plane Curve (平面曲线)")
    return module


def test_equal_aspect_is_on_by_default(qapp):
    module = ModDrtBatch()

    assert hasattr(module, "cb_equal_aspect"), "应当有等比例坐标开关"
    assert module.cb_equal_aspect.isChecked() is True, "默认应当勾选（否则 Nyquist 会被拉长）"


def test_equal_aspect_makes_one_ohm_equal_in_both_directions(qapp, tmp_workdir):
    module = _prepared(tmp_workdir)

    module.cb_equal_aspect.setChecked(True)
    module._render_current_view()

    assert module.ax.get_aspect() == pytest.approx(1.0), module.ax.get_aspect()
    assert module.ax.get_box_aspect() is None, "等比例时不应再设置画框比例"


def test_ratio_takes_over_when_equal_aspect_is_off(qapp, tmp_workdir):
    module = _prepared(tmp_workdir)

    module.cb_equal_aspect.setChecked(False)
    module._render_current_view()

    assert module.ax.get_box_aspect() == pytest.approx(3.0 / 4.0), module.ax.get_box_aspect()


def test_log_axes_ignore_equal_aspect(qapp, tmp_workdir):
    """对数轴（X=Frequency、DRT 的 γ–τ）不能强加等比例，否则会毁掉图的含义。"""
    module = _prepared(tmp_workdir)
    module.dd_eis_x.setCurrentText("Freq/Hz")
    module.cb_equal_aspect.setChecked(True)

    module._render_current_view()

    assert module.ax.get_xscale() == "log"
    assert module.ax.get_box_aspect() == pytest.approx(3.0 / 4.0)


def test_equal_aspect_also_applies_to_the_nyquist_overlay_style(qapp, tmp_workdir):
    module = _prepared(tmp_workdir)
    module.dd_render_style.setCurrentText("Nyquist Overlay (序列彩色叠加)")

    module._render_current_view()

    assert module.ax.get_aspect() == pytest.approx(1.0)
