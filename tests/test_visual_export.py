"""第三片（D 组可视化）：非稳健峰的图上标注 + 整套矢量图导出。

背景：我先核实了"可信带没画进图"这个记忆 —— **是错的，早就画了**（components.py 的 fill_between）。
所以这一片做两个**真实**缺口：
1. 峰稳健性报告已经算出来了，但 DRT 图上没有任何标记（§18.4 记录过）；
2. 只能导出当前一张图，投稿通常要 Nyquist + DRT + 分峰 + K-K 一整套。
"""

import numpy as np
import pytest

from core.models import DRTDataState
from core.robustness import PeakStability, StabilityReport


def _peak(tau, survival, robust, area=100.0, reasons=None):
    return PeakStability(
        tau=tau, survival=survival, gamma_median=area, gamma_iqr=(area * 0.9, area * 1.1),
        area_median=area, area_range=(area * 0.8, area * 1.2),
        tau_spread_decades=0.02 if robust else 0.55,
        robust=robust, reasons=list(reasons or []),
    )


def _report():
    return StabilityReport(
        runs=9, runs_used=9, runs_failed=0,
        lambda_factors=(0.1, 1.0, 10.0), band_factors=(1.0, 1.3, 1.6),
        peaks=[
            _peak(1e-3, 1.0, True),
            _peak(1e-1, 0.22, False, area=5.0, reasons=["存活率 22% 低于阈值 60%"]),
        ],
    )


def _state_with_drt(robustness=None):
    """注意：必须让 `is_loaded()` 为真 —— `update_plot` 会在此之前直接返回。"""
    state = DRTDataState()
    freq = np.logspace(5, -2, 45)
    w = 2.0 * np.pi * freq
    state.freq = freq
    state.Z_exp = 10.0 + 1.0 / (1.0 / 80.0 + 1j * w * 1e-4)
    tau = np.logspace(-6, 1, 200)
    state.tau_vec = tau
    state.gamma = 100.0 * np.exp(-0.5 * ((np.log(tau) + 3.0) / 0.5) ** 2)
    state.robustness = robustness
    return state


def _vertical_lines(ax):
    return [line for line in ax.get_lines()
            if line.get_linestyle() in ("--", "dashed", "dashdot") and len(line.get_xdata()) == 2]


# ------------------------------------------------------- 非稳健峰的图上标注
def test_fragile_peak_is_marked_on_the_drt_plot(qapp):
    from modules.components import PlotPanel

    panel = PlotPanel()
    panel.update_plot(_state_with_drt(_report()), "Relaxation Time (DRT)")

    marks = _vertical_lines(panel.ax)
    xs = [float(line.get_xdata()[0]) for line in marks]
    assert any(abs(value - 1e-1) <= 1e-12 for value in xs), f"非稳健峰未被标出: {xs}"
    assert not any(abs(value - 1e-3) <= 1e-12 for value in xs), "稳健峰不该被标出"

    legend = panel.ax.get_legend()
    assert legend is not None
    assert any("Non-robust" in text.get_text() for text in legend.get_texts()), (
        [text.get_text() for text in legend.get_texts()]
    )


def test_no_marks_without_a_robustness_report(qapp):
    from modules.components import PlotPanel

    panel = PlotPanel()
    panel.update_plot(_state_with_drt(None), "Relaxation Time (DRT)")
    assert _vertical_lines(panel.ax) == []

    panel.update_plot(_state_with_drt(_report()), "Nyquist Plot (EIS Data)")
    assert _vertical_lines(panel.ax) == []


def test_marks_are_inside_the_plotted_tau_range(qapp):
    """峰位落在网格外的（极端情况）不应把坐标轴拉爆。"""
    from modules.components import PlotPanel

    report = _report()
    report.peaks.append(_peak(1e6, 0.1, False, area=1.0, reasons=["超出网格"]))
    panel = PlotPanel()
    panel.update_plot(_state_with_drt(report), "Relaxation Time (DRT)")

    for line in _vertical_lines(panel.ax):
        value = float(line.get_xdata()[0])
        assert 1e-6 <= value <= 1e1, value


# ----------------------------------------------------------- 整套矢量图导出
def _ready_module():
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    freq = np.logspace(5, -2, 45)
    w = 2.0 * np.pi * freq
    module.data_state.freq = freq
    module.data_state.Z_exp = 10.0 + 1.0 / (1.0 / 80.0 + 1j * w * 1e-4)
    module.data_state.tau_vec = np.logspace(-6, 1, 200)
    module.data_state.gamma = 100.0 * np.exp(-0.5 * ((np.log(module.data_state.tau_vec) + 3.0) / 0.5) ** 2)
    module.data_state.robustness = _report()
    module.current_filename = "EIS-p-1"
    return module


def test_export_all_figures_writes_every_available_view(qapp, tmp_workdir, monkeypatch):
    module = _ready_module()
    original_view = module.plot_panel.dd_view.currentText()
    monkeypatch.setattr(
        "modules.drt_single.QFileDialog.getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(tmp_workdir)),
    )

    written = module._export_all_figures()

    assert len(written) >= 2, written
    for path in written:
        assert path.exists() and path.stat().st_size > 0, path
        head = path.read_text(encoding="utf-8", errors="ignore")[:400]
        assert "<?xml" in head and "svg" in head.lower(), (path.name, head[:80])
    names = sorted(path.name for path in written)
    assert any("nyquist" in name for name in names), names
    assert any("drt" in name for name in names), names
    # 导出完必须把界面恢复成用户原来在看的视图
    assert module.plot_panel.dd_view.currentText() == original_view


def test_export_all_figures_excludes_views_without_data(qapp, tmp_workdir, monkeypatch):
    """没有分峰/K-K 结果时，那两个视图**直接不参与导出**（而不是渲染出空图）。"""
    module = _ready_module()
    logs = []
    module.log_ready.connect(logs.append)
    monkeypatch.setattr(
        "modules.drt_single.QFileDialog.getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(tmp_workdir)),
    )

    written = module._export_all_figures()

    names = [path.name for path in written]
    assert not any("peaks" in name for name in names), names
    assert not any("kk" in name for name in names), names
    assert names, "至少应导出已具备数据的视图"
    assert any("已导出" in message for message in logs), logs


def test_export_all_figures_reports_a_view_that_fails_to_render(qapp, tmp_workdir, monkeypatch):
    """某个视图渲染失败时：跳过它、继续导出其余、并如实告知（不能整体崩掉）。"""
    module = _ready_module()
    logs = []
    module.log_ready.connect(logs.append)
    monkeypatch.setattr(
        "modules.drt_single.QFileDialog.getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(tmp_workdir)),
    )

    real_refresh = module._refresh_plot
    state = {"calls": 0}

    def flaky_refresh():
        state["calls"] += 1
        if state["calls"] == 1:
            raise RuntimeError("模拟渲染失败")
        return real_refresh()

    monkeypatch.setattr(module, "_refresh_plot", flaky_refresh)

    written = module._export_all_figures()

    assert any("跳过" in message for message in logs), logs
    assert len(written) == len(module._available_figure_views()) - 1, written


def test_export_all_figures_requires_loaded_data(qapp, tmp_workdir, monkeypatch):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    logs = []
    module.log_ready.connect(logs.append)
    monkeypatch.setattr(
        "modules.drt_single.QFileDialog.getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(tmp_workdir)),
    )

    written = module._export_all_figures()

    assert written == []
    assert not list(tmp_workdir.iterdir())
    assert any("请先" in message or "没有" in message for message in logs), logs


def test_export_all_figures_is_cancellable(qapp, tmp_workdir, monkeypatch):
    module = _ready_module()
    monkeypatch.setattr(
        "modules.drt_single.QFileDialog.getExistingDirectory",
        staticmethod(lambda *args, **kwargs: ""),
    )
    assert module._export_all_figures() == []
    assert not list(tmp_workdir.iterdir())


def test_export_all_button_exists(qapp):
    module = _ready_module()
    assert hasattr(module.ctrl_panel, "btn_export_all")
    module.ctrl_panel.enable_post_processing(True)
    assert module.ctrl_panel.btn_export_all.isEnabled()
    assert hasattr(module.ctrl_panel, "export_all_requested")
