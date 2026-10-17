"""纵向等间隔偏移（2D 瀑布/堆叠）：谱多时把每条谱在 y 上移 i×Δ，避免全叠在一起。

用户报告：55 条谱全叠在一张图上读不出来，希望"每个 EIS 在纵轴上等间隔偏移"。
实现：勾选「纵向等间隔偏移」+ 设 Δ（Ω）后，第 i 条谱画成 -Z'' + i·Δ；
纵轴标题会标注映射关系，且**自动退出等比例坐标**（此时纵轴已不是纯 -Z''）。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch

NYQUIST_STYLE = "Nyquist Overlay (序列彩色叠加)"
PLANE_STYLE = "Plane Curve (平面曲线)"


def _identical_spectra(tmp_workdir, count=4):
    """写 count 个**完全相同**的文件：这样任意相邻两条曲线的差别就只剩偏移量。"""
    work = tmp_workdir / "same"
    work.mkdir(parents=True, exist_ok=True)
    freq = np.logspace(5, -2, 50)
    omega = 2.0 * np.pi * freq
    z = 10.0 + 800.0 / (1 + (1j * omega * 0.02) ** 0.85) + 400.0 / (1 + (1j * omega * 30.0) ** 0.9)
    for index in range(count):
        with open(work / f"EIS-p-{index + 1:02d}.csv", "w", encoding="utf-8") as handle:
            handle.write("Freq/Hz,Z'/ohm,Z''/ohm\n")
            for f, zi in zip(freq, z):
                handle.write(f"{f:.6g},{zi.real:.6g},{zi.imag:.6g}\n")
    module = ModDrtBatch()
    module.resize(1100, 900)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    return module


def test_offset_controls_exist_and_default_to_off(qapp):
    module = ModDrtBatch()

    assert hasattr(module, "cb_y_offset"), "应当有纵向偏移开关"
    assert hasattr(module, "spin_y_offset"), "应当能设偏移步长"
    assert module.cb_y_offset.isChecked() is False, "默认不应偏移（否则容易误读）"


def test_each_curve_is_shifted_by_a_constant_step(qapp, tmp_workdir):
    module = _identical_spectra(tmp_workdir, count=4)
    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    module.cb_y_offset.setChecked(True)
    module.spin_y_offset.setValue(150.0)

    module._render_current_view()

    curves = [np.asarray(line.get_ydata(), dtype=float) for line in module.ax.lines]
    assert len(curves) == 4, len(curves)
    for previous, current in zip(curves[:-1], curves[1:]):
        shift = float(np.mean(current - previous))
        assert shift == pytest.approx(150.0, rel=1e-6), shift


def test_offset_disables_equal_aspect_and_is_documented_on_the_axis(qapp, tmp_workdir):
    module = _identical_spectra(tmp_workdir, count=3)
    module.dd_render_style.setCurrentText(NYQUIST_STYLE)

    module.cb_y_offset.setChecked(True)
    module.spin_y_offset.setValue(100.0)
    module._render_current_view()
    assert module.ax.get_aspect() == "auto", "有偏移时等比例没有意义，必须退出"
    assert "k" in module.ax.get_ylabel() and "100" in module.ax.get_ylabel(), module.ax.get_ylabel()

    module.cb_y_offset.setChecked(False)
    module._render_current_view()
    assert module.ax.get_aspect() == pytest.approx(1.0), "关掉偏移后应回到等比例"
    assert "k×" not in module.ax.get_ylabel(), module.ax.get_ylabel()


def test_offset_is_not_applied_when_unchecked(qapp, tmp_workdir):
    module = _identical_spectra(tmp_workdir, count=3)
    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    module.cb_y_offset.setChecked(False)

    module._render_current_view()

    curves = [np.asarray(line.get_ydata(), dtype=float) for line in module.ax.lines]
    for previous, current in zip(curves[:-1], curves[1:]):
        assert float(np.mean(np.abs(current - previous))) == pytest.approx(0.0, abs=1e-9)


def test_plane_curve_style_also_honours_the_offset(qapp, tmp_workdir):
    module = _identical_spectra(tmp_workdir, count=3)
    module.dd_render_style.setCurrentText(PLANE_STYLE)
    module.cb_y_offset.setChecked(True)
    module.spin_y_offset.setValue(75.0)

    module._render_current_view()

    curves = [np.asarray(line.get_ydata(), dtype=float) for line in module.ax.lines]
    assert float(np.mean(curves[1] - curves[0])) == pytest.approx(75.0, rel=1e-6)
