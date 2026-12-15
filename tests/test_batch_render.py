"""批量模块多谱可视化：跨谱网格一致性（B1）。

每个谱的 tau 网格长度取决于它自己的频段，因此批量结果 CSV 的行数常常不同。
2D Map（等高图）必须能把它们画在同一张图上，而不是崩溃或错位。
"""

import numpy as np
import pandas as pd

from modules import drt_batch
from modules.drt_batch import ModDrtBatch, build_common_grid


def _gamma_of_tau(tau):
    """解析式 gamma(log tau)，作为独立于实现的期望值来源。"""
    return np.exp(-((np.log10(tau) + 1.0) ** 2))


def _write_drt_csv(path, n_tau, tau_lo, tau_hi):
    tau = np.logspace(np.log10(tau_lo), np.log10(tau_hi), n_tau)
    gamma = np.exp(-((np.log10(tau) + 1.0) ** 2))
    pd.DataFrame(
        {
            "Freq_Hz": 1.0 / (2.0 * np.pi * tau),
            "Tau_s": tau,
            "Log_Tau": np.log10(tau),
            "Gamma_Ohm": gamma,
        }
    ).to_csv(path, index=False)
    return tau


def _select(combo, text):
    for i in range(combo.count()):
        if text in combo.itemText(i):
            combo.setCurrentIndex(i)
            return
    raise AssertionError(f"{text!r} not found in {[combo.itemText(i) for i in range(combo.count())]}")


def test_2d_map_renders_when_spectra_have_different_grid_lengths(qapp, tmp_workdir):
    """两个谱的 DRT 网格点数不同（260 vs 160），2D Map 仍须正常出图。"""
    _write_drt_csv(tmp_workdir / "EIS-p-1_DRT.csv", 260, 1e-4, 1e3)
    _write_drt_csv(tmp_workdir / "EIS-p-2_DRT.csv", 160, 1e-3, 1e2)

    mod = ModDrtBatch()
    mod.edit_drt_dir.setText(str(tmp_workdir))
    _select(mod.dd_panel_view, "DRT Results Overlay")
    _select(mod.dd_render_style, "2D Map")

    mod._render_current_view()  # 修复前：ValueError: could not broadcast (160,) into (260,)

    ax = mod.ax
    assert ax.has_data(), "2D Map 未画出任何数据"
    assert ax.get_xscale() == "log"
    x_lo, x_hi = ax.get_xlim()
    assert x_lo <= 1e-4 * 1.01, f"横轴未覆盖最宽的 tau 下界: {x_lo}"
    assert x_hi >= 1e3 * 0.99, f"横轴未覆盖最宽的 tau 上界: {x_hi}"


def test_common_grid_aligns_curves_from_different_grids():
    """两条不同网格的曲线必须被插值到同一条公共网格，且保持数值正确（不错位）。"""
    tau_a = np.logspace(-4, 3, 260)
    tau_b = np.logspace(-3, 2, 160)

    x_mesh, grid, z_matrix = build_common_grid(
        [(tau_a, _gamma_of_tau(tau_a)), (tau_b, _gamma_of_tau(tau_b))], "Tau_s"
    )

    assert z_matrix.shape[0] == 2, "每个谱必须占一行"
    assert z_matrix.shape[1] == len(grid)
    assert x_mesh[0] <= 1e-4 and x_mesh[-1] >= 1e3, "公共网格必须覆盖并集范围"

    expected = _gamma_of_tau(10.0 ** grid)  # 独立期望值：解析式本身
    ranges = [
        (np.log10(tau_a[0]), np.log10(tau_a[-1])),
        (np.log10(tau_b[0]), np.log10(tau_b[-1])),
    ]
    for row, (lo, hi) in zip(z_matrix, ranges):
        inside = (grid >= lo) & (grid <= hi)
        assert np.isnan(row[~inside]).all(), "超出该谱自身 tau 范围的点必须留空，不得外推成假平台"
        assert np.allclose(row[inside], expected[inside], rtol=1e-3, atol=1e-4), "插值后与解析值不符（曲线错位）"


def test_common_grid_handles_descending_frequency_axis():
    """批量结果的 Freq_Hz 列是递减的，公共网格仍须递增且数值正确。"""
    tau = np.logspace(-4, 3, 200)
    freq = 1.0 / (2.0 * np.pi * tau)  # 递减
    x_mesh, grid, z_matrix = build_common_grid([(freq, _gamma_of_tau(tau))], "Freq_Hz")

    assert np.all(np.diff(x_mesh) > 0), "输出横坐标必须单调递增"
    expected = _gamma_of_tau(1.0 / (2.0 * np.pi * 10.0 ** grid))
    assert np.allclose(z_matrix[0], expected, rtol=1e-3, atol=1e-4)


def test_2d_map_with_single_spectrum_shows_hint_instead_of_raising(qapp, tmp_workdir):
    """只有 1 个谱时无法做等高图：应给出提示，而不是 contourf 抛 TypeError。

    实测 matplotlib 会抛 "Input z must be at least a (2, 2) shaped array"，
    在 GUI 里这类异常会 abort 整个程序。
    """
    _write_drt_csv(tmp_workdir / "EIS-p-1_DRT.csv", 120, 1e-3, 1e2)

    mod = ModDrtBatch()
    mod.edit_drt_dir.setText(str(tmp_workdir))
    _select(mod.dd_panel_view, "DRT Results Overlay")
    _select(mod.dd_render_style, "2D Map")  # 修复前：TypeError
    mod._render_current_view()               # 控件信号防抖，显式渲染一次

    texts = [t.get_text() for t in mod.ax.texts]
    assert any("at least 2 spectra" in text for text in texts), f"未给出『至少需要 2 个谱』的提示: {texts}"


def test_render_failure_is_caught_and_shown_instead_of_crashing(qapp, tmp_workdir, monkeypatch):
    """绘图内部出错时必须就地降级：记录日志 + 在图上提示，而不是把异常抛出槽外。"""
    _write_drt_csv(tmp_workdir / "EIS-p-1_DRT.csv", 120, 1e-3, 1e2)
    _write_drt_csv(tmp_workdir / "EIS-p-2_DRT.csv", 100, 1e-3, 1e2)

    mod = ModDrtBatch()
    mod.edit_drt_dir.setText(str(tmp_workdir))
    logs = []
    mod.log_ready.connect(logs.append)
    _select(mod.dd_panel_view, "DRT Results Overlay")
    _select(mod.dd_render_style, "2D Map")

    def explode(*args, **kwargs):
        raise RuntimeError("grid boom")

    # 渲染逻辑已拆到 modules/batch_view.py，补丁要打在它实际使用的那份引用上
    import modules.batch_view as batch_view

    monkeypatch.setattr(batch_view, "build_common_grid", explode)

    mod._render_current_view()  # 修复前：RuntimeError 逃出槽函数（在 GUI 里会 abort 进程）

    assert any("grid boom" in msg for msg in logs), f"未把绘图异常写进日志: {logs}"
    assert any("grid boom" in text.get_text() for text in mod.ax.texts), "未在画布上给出失败提示"
