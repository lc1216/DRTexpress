"""批量模块的 Nyquist 序列叠加模式（原位 EIS 演化的标准画法）。

用户给了一张参考图：一系列 Nyquist 谱按序列用统一色阶叠起来（浅→深），
这是看"阻抗随时间/循环怎么演化"的常用画法。这里钉住三件事：
1. 样式选项出现在 EIS 叠加视图里；
2. 每个文件一条曲线、线性且等比例坐标、有色标；
3. 缺列/无可用列时给提示而不是崩（绘图异常会终止 PyQt 进程，必须拦住）。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch

NYQUIST_STYLE = "Nyquist Overlay (序列彩色叠加)"


def _write_eis(path, real, imag, header=("Freq/Hz", "Z'/ohm", "Z''/ohm")):
    freq = np.logspace(4, -1, real.size)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for f, re_part, im_part in zip(freq, real, imag):
            handle.write(f"{f:.6g},{re_part:.6g},{im_part:.6g}\n")


def _semicircles(count=4):
    data = []
    theta = np.linspace(0.02, 0.98, 40) * np.pi
    for index in range(count):
        radius = 8.0 + 2.0 * index
        real = radius * (1.0 - np.cos(theta))
        imag = -radius * np.sin(theta)          # 负虚部（Nyquist 惯例）
        data.append((real, imag))
    return data


def _prepared_module(tmp_workdir, count=4, header=("Freq/Hz", "Z'/ohm", "Z''/ohm")):
    work = tmp_workdir / "eis"
    work.mkdir(parents=True, exist_ok=True)
    for index, (real, imag) in enumerate(_semicircles(count)):
        _write_eis(work / f"EIS-p-{index + 1}.csv", real, imag, header=header)

    module = ModDrtBatch()
    module.resize(1100, 800)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    return module


def test_nyquist_overlay_is_offered_in_the_eis_view(qapp):
    module = ModDrtBatch()
    module.dd_panel_view.setCurrentText("EIS Data Overlay")

    styles = [module.dd_render_style.itemText(i)
              for i in range(module.dd_render_style.count())]

    assert NYQUIST_STYLE in styles, styles


def test_nyquist_overlay_draws_one_curve_per_spectrum(qapp, tmp_workdir):
    module = _prepared_module(tmp_workdir, count=4)

    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    module._render_current_view()

    assert len(module.ax.lines) == 4, len(module.ax.lines)
    assert module.ax.get_xscale() == "linear"
    assert module.ax.get_yscale() == "linear"
    assert "Nyquist Overlay (4 spectra)" in module.ax.get_title()
    # 色标：fig 里应当多出第二个 axes（colorbar）
    assert len(module.fig.axes) >= 2, len(module.fig.axes)
    assert "Sequence" in module.fig.axes[-1].get_ylabel()


def test_nyquist_overlay_uses_real_part_on_x_and_negative_imaginary_on_y(qapp, tmp_workdir):
    module = _prepared_module(tmp_workdir, count=2)

    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    module._render_current_view()

    line = module.ax.lines[0]
    xs = np.asarray(line.get_xdata(), dtype=float)
    ys = np.asarray(line.get_ydata(), dtype=float)
    assert xs.min() >= -1e-6, "横轴应当是 Z'（我们造的数据从 0 开始）"
    assert ys.max() >= 0.0 and ys.max() > 1.0, "纵轴应当是 -Z''（正值圆弧）"


def test_nyquist_overlay_falls_back_when_minus_z_double_prime_is_missing(qapp, tmp_workdir):
    """只给 Z'' 列（没有 -Z''）时应当自动取负，而不是画成空图。"""
    module = _prepared_module(tmp_workdir, count=2,
                              header=("Freq/Hz", "Z'/ohm", "Z''/ohm"))
    module._render_current_view()

    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    module._render_current_view()

    assert len(module.ax.lines) == 2, len(module.ax.lines)
    ys = np.asarray(module.ax.lines[0].get_ydata(), dtype=float)
    assert ys.max() > 1.0, "取负之后纵轴应当是正的圆弧高度"


def test_nyquist_overlay_reports_when_no_usable_columns(qapp, tmp_workdir):
    """没有 Z'/Z'' 列时给画布提示（绘图异常会让 PyQt 进程终止，必须拦住）。"""
    work = tmp_workdir / "bad"
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "EIS-p-1.csv", "w", encoding="utf-8") as handle:
        handle.write("something,else\n1,2\n3,4\n")

    module = ModDrtBatch()
    module.resize(900, 700)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    module._render_current_view()

    texts = [text.get_text() for text in module.ax.texts]
    assert any("Nyquist" in text for text in texts), texts
