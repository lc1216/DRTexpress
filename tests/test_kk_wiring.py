"""T2.5 接线：Lin-KK 进入 worker、单谱模块、绘图与导出。

同时钉住一个行为改动：K-K 检验只需要**实测谱**，不再要求先跑完反演
（原实现把"实验 vs DRT 拟合"的残差当作 K-K 检验，所以必须先有拟合结果）。
"""

import numpy as np
import pytest

from core.config import DRTConfig
from core.kk import KKResult
from core.models import DRTDataState
from core.workers import KKWorker
from modules.drt_single import ModDrtSingle


def _compliant_spectrum(n=50, r_inf=12.0):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = np.full_like(w, r_inf, dtype=complex)
    Z += 50.0 / (1.0 + 1j * w * 1e-3) + 150.0 / (1.0 + 1j * w * 1e-2)
    return f, Z


def test_kk_worker_emits_a_lin_kk_result(qapp):
    f, Z = _compliant_spectrum()
    state = DRTDataState()
    state.freq = f
    state.Z_exp = Z

    payload = {}
    logs = []
    worker = KKWorker(state, config=DRTConfig())
    worker.result_ready.connect(lambda value: payload.update(value))
    worker.log_msg.connect(logs.append)

    worker.run()

    assert "kk" in payload, "worker 未产出 Lin-KK 结果"
    result = payload["kk"]
    assert isinstance(result, KKResult)
    assert result.is_compliant, result.verdict
    assert any("PASS" in msg for msg in logs), logs
    assert any("Lin-KK" in msg for msg in logs), logs


def test_kk_worker_works_without_any_drt_fit(qapp):
    """不需要 Z_fit：K-K 检验是数据自身的属性。"""
    f, Z = _compliant_spectrum()
    state = DRTDataState()
    state.freq = f
    state.Z_exp = Z
    assert state.Z_fit is None

    payload, errors = {}, []
    worker = KKWorker(state, config=DRTConfig())
    worker.result_ready.connect(lambda value: payload.update(value))
    worker.error.connect(errors.append)

    worker.run()

    assert not errors, errors
    assert payload["fit_residual"] is None, "没有拟合结果时不应编造拟合残差"
    assert payload["kk"].is_compliant


def test_kk_worker_reports_non_compliant_data(qapp):
    f, Z = _compliant_spectrum()
    state = DRTDataState()
    state.freq = f
    state.Z_exp = Z.real + 1.5j * Z.imag  # 破坏 K-K 关系

    payload, logs = {}, []
    worker = KKWorker(state, config=DRTConfig())
    worker.result_ready.connect(lambda value: payload.update(value))
    worker.log_msg.connect(logs.append)

    worker.run()

    assert not payload["kk"].is_compliant
    assert any("FAIL" in msg for msg in logs), logs


def test_single_module_kk_check_no_longer_requires_an_inversion(qapp):
    single = ModDrtSingle()
    f, Z = _compliant_spectrum()
    single.data_state.freq = f
    single.data_state.Z_exp = Z
    single.ctrl_panel.enable_post_processing(True)

    logs = []
    single.log_ready.connect(logs.append)
    single._start_kk_check()

    assert single.kk_worker.wait(60000), "K-K 线程未结束"
    qapp.processEvents()

    assert single.data_state.kk_result is not None, "未把 Lin-KK 结果写入状态"
    assert single.data_state.kk_result.is_compliant
    assert not any("请先加载数据并执行全局反演" in msg for msg in logs), logs
    assert single.ctrl_panel.btn_run_kk.isEnabled(), "检验结束后按钮未恢复"


def test_kk_plot_shows_verdict_and_tolerance_band(qapp):
    single = ModDrtSingle()
    f, Z = _compliant_spectrum()
    single.data_state.freq = f
    single.data_state.Z_exp = Z
    single.ctrl_panel.enable_post_processing(True)
    single._start_kk_check()
    single.kk_worker.wait(60000)
    qapp.processEvents()

    single.plot_panel.dd_view.setCurrentText("K-K Validation Residuals")
    single._refresh_plot()

    texts = [t.get_text() for t in single.plot_panel.ax.texts]
    assert any("Lin-KK" in text and "%" in text for text in texts), f"画布未给出检验结论: {texts}"

    # 容差带：横线上必须出现 ±tolerance 的参考值
    values = []
    for line in single.plot_panel.ax.lines:
        values.extend(np.ravel(line.get_ydata()).tolist())
    assert any(abs(float(v) - 1.0) < 1e-9 for v in values), f"未画出 1% 容差线: {values[:20]}"


def test_kk_export_contains_model_and_verdict(qapp, tmp_workdir, monkeypatch, no_blocking_dialogs):
    from PyQt6.QtWidgets import QFileDialog, QDialog

    single = ModDrtSingle()
    f, Z = _compliant_spectrum()
    single.data_state.freq = f
    single.data_state.Z_exp = Z
    single.data_state.tau_vec = np.logspace(-4, 3, 100)
    single.data_state.gamma = np.ones(100)
    single.data_state.Z_fit = Z * 1.0
    single.current_filename = "KKSample"
    single.ctrl_panel.enable_post_processing(True)
    logs = []
    single.log_ready.connect(logs.append)

    # 先真跑一次 Lin-KK，让状态里真的有结果
    single._start_kk_check()
    assert single.kk_worker.wait(60000)
    qapp.processEvents()
    assert single.data_state.kk_result is not None

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_workdir)))
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr("modules.drt_single.ExportSelectionDialog.get_selected_options",
                        lambda self: {"drt": False, "ecm": False, "kk": True, "eis": False, "cfg": False,
                                      "is_csv": False})
    single._open_export_dialog()

    target = tmp_workdir / "KKSample_KK_Residuals.txt"
    assert target.exists(), f"未导出 K-K 残差文件（目录内: {list(tmp_workdir.iterdir())}）；日志: {logs}"
    text = target.read_text(encoding="utf-8")
    assert "Lin-KK" in text and "tolerance" in text, "导出文件缺少检验结论"
    header = [line for line in text.splitlines() if line.startswith("#")][0]
    assert "PASS" in header or "FAIL" in header, header
