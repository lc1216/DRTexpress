"""P4：EIS 拟合界面的扩展预设 + 后台自动建电路搜索/候选表/导出。"""

import time

import numpy as np
import pandas as pd
import pytest

import modules.circuit_fit as cf_ui
from core.circuit_search import (
    CircuitSearchConfig, default_seed_circuits, search_circuits as real_search_circuits,
)

FREQUENCY = np.logspace(5, -2, 45)


def _write_eis(path, freq, z):
    rows = ["Freq,Zre,Zim"] + [
        f"{f:.12g},{zi.real:.12g},{zi.imag:.12g}" for f, zi in zip(freq, z)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _values(circuit, mapping):
    return [mapping[spec.name] for spec in circuit.params]


def _wait_for_worker(qapp, module, timeout_ms=30000):
    worker = module.auto_worker
    assert worker is not None, "Auto Search should create a worker"
    assert worker.wait(timeout_ms), "Auto Search worker did not finish in time"
    for _ in range(100):
        qapp.processEvents()
        if module.auto_worker is None:
            break
        time.sleep(0.01)
    assert module.auto_worker is None, "worker 完成后应被清理"


def test_module_has_extended_circuit_presets_and_can_fit_one(qapp, tmp_workdir):
    from modules.circuit_fit import ModCircuitFit

    module = ModCircuitFit()
    seeds = default_seed_circuits()
    assert module.dd_model.count() == 4 + len(seeds[4:]) == 15
    assert module.lbl_weighting_hint.isHidden() is True
    assert module.plot_panel.schematic_view.has_pixmap() is True
    assert module.plot_panel.schematic_view.circuit.formula == "(Cdl ∥ Rct) + Rs"

    module.cb_auto_thorough.setChecked(True)
    thorough = module._build_auto_config()
    assert (thorough.max_elements, thorough.max_parameters, thorough.max_rounds,
            thorough.beam_width, thorough.max_evaluated, thorough.finalists,
            thorough.refine_starts) == (10, 12, 3, 4, 160, 8, 32)
    module.cb_auto_thorough.setChecked(False)
    standard = module._build_auto_config()
    assert (standard.max_elements, standard.max_parameters, standard.max_rounds,
            standard.max_evaluated, standard.refine_starts) == (6, 10, 1, 64, 16)

    # L + R(RQ)：通用 DSL 预设，走 fit_network 而不是旧的命名模型
    preset = seeds[7]
    assert "L0" in preset.formula and "Q(Q1)" in preset.formula
    matches = [i for i in range(module.dd_model.count())
               if getattr(module.dd_model.itemData(i), "formula", None) == preset.formula]
    assert matches, "扩展预设应当在下拉框中"
    module.dd_model.setCurrentIndex(matches[0])
    assert "通用 DSL" in module.lbl_model_desc.text()
    assert module.plot_panel.schematic_view.circuit.formula == preset.formula

    q = 1e-3 ** 0.85 / 150.0
    mapping = {"L0": 1e-5, "Rs": 10.0, "Rct": 150.0, "Q1": q, "alpha1": 0.85}
    z = preset.evaluate(_values(preset, mapping), FREQUENCY)
    path = _write_eis(tmp_workdir / "EIS-p-1.csv", FREQUENCY, z)
    assert module.load_file(str(path)) is True
    assert module._run_fit() is True
    assert module.fit_result is not None
    assert module.fit_result.model_key == preset.formula
    assert module.fit_result.r2 == pytest.approx(1.0, abs=1e-7)
    assert module.fit_result.params["L0"] == pytest.approx(1e-5, rel=1e-3)
    assert module.table_params.rowCount() == 5       # 5 个拟合参数，无旧模型派生量
    assert module.btn_export_fit.isEnabled()
    legend = module.plot_panel.fig.axes[0].get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["Measured", "Fit"]


def test_auto_build_runs_in_background_shows_ranked_candidate_and_exports(
        qapp, tmp_workdir, monkeypatch):
    from modules.circuit_fit import ModCircuitFit

    rc = default_seed_circuits()[0]
    mapping = {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}
    z = rc.evaluate(_values(rc, mapping), FREQUENCY)
    path = _write_eis(tmp_workdir / "EIS-p-1.csv", FREQUENCY, z)

    def fast_search(freq, z_data, *, config=None, tau_hints=(), cancel_check=None):
        small = CircuitSearchConfig(
            weighting=(config.weighting if config is not None else "modulus"),
            max_rounds=0, max_evaluated=2, finalists=1,
            screen_starts=3, refine_starts=4,
        )
        return real_search_circuits(
            freq, z_data, config=small, seed_circuits=[rc],
            tau_hints=tau_hints, cancel_check=cancel_check,
        )

    monkeypatch.setattr(cf_ui, "search_circuits", fast_search)

    module = ModCircuitFit()
    assert module.btn_auto_search.isEnabled() is False
    assert module.load_file(str(path)) is True
    assert module.btn_auto_search.isEnabled() is True
    logs = []
    module.log_ready.connect(logs.append)

    module._start_auto_search()
    assert module.auto_worker is not None
    assert module._auto_running is True
    assert module.btn_auto_search.isEnabled() is False
    assert module.btn_auto_cancel.isEnabled() is True
    assert module.btn_load.isEnabled() is False
    assert module.btn_builder.isEnabled() is False
    assert module.progress_auto.isHidden() is False

    _wait_for_worker(qapp, module, 30000)

    assert module.search_result is not None
    assert len(module.search_result.candidates) == 1
    assert module.table_candidates.rowCount() == 1
    assert module.table_candidates.item(0, 1).text() == rc.formula
    assert module.fit_result is module.search_result.best.result
    assert module.fit_result.model_key == rc.formula
    assert module.table_params.rowCount() == 3       # RC 的 3 个参数（通用 derived 为空）
    assert module.table_params.item(0, 1).text()
    assert module.plot_panel.result is module.fit_result
    assert module.plot_panel.schematic_view.circuit.formula == rc.formula
    assert module.plot_panel.schematic_view.has_pixmap() is True
    assert module._circuit_for_builder().formula == rc.formula
    assert module.btn_export_fit.isEnabled() is True
    assert module.btn_export_candidates.isEnabled() is True
    assert module.btn_auto_search.isEnabled() is True
    assert module.btn_auto_cancel.isEnabled() is False
    assert module.btn_load.isEnabled() is True
    assert module.btn_builder.isEnabled() is True
    assert "Done:" in module.lbl_auto_status.text()
    assert rc.formula in module.lbl_candidate_detail.text()
    assert "rel. RMSE=" in module.lbl_candidate_detail.text()
    assert any("自动建电路完成" in line for line in logs)
    assert any("已选择自动候选" in line for line in logs)
    report_path = tmp_workdir / "EIS-p-1_EIS_Analysis_Report.html"
    assert report_path.exists(), "自动拟合完成后应自动生成分析报告"
    assert module.last_report_path == str(report_path)
    report_text = report_path.read_text(encoding="utf-8")
    assert rc.formula in report_text and "EIS-p-1.csv" in report_text
    assert report_text.count("data:image/png;base64,") == 4
    assert 'alt="Equivalent circuit"' in report_text
    assert "等效电路原理图" in report_text
    assert module.btn_save_report.isEnabled() is True
    assert module.btn_open_report.isEnabled() is True
    assert "auto-saved" in module.lbl_report_status.text()
    assert any("已生成分析报告" in line for line in logs)

    saved_report = tmp_workdir / "saved_analysis_report.html"
    monkeypatch.setattr(cf_ui.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *args, **kwargs: (str(saved_report), "")))
    module._handle_save_report()
    assert saved_report.exists()
    assert module.last_report_path == str(saved_report)
    assert "(saved)" in module.lbl_report_status.text()
    assert any("已保存分析报告" in line for line in logs)

    target = tmp_workdir / "EIS-p-1_CircuitCandidates.csv"
    monkeypatch.setattr(cf_ui.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *args, **kwargs: (str(target), "")))
    module._handle_export_candidates()
    assert target.exists()
    frame = pd.read_csv(target)
    assert len(frame) == 1
    assert frame.iloc[0]["Circuit"] == rc.formula
    assert frame.iloc[0]["Rank"] == 1

    # 加载新数据会清掉旧的候选/选择，但保留已加载数据的按钮可用。
    second = _write_eis(tmp_workdir / "EIS-p-2.csv", FREQUENCY, z)
    assert module.load_file(str(second)) is True
    assert module.search_result is None
    assert module.table_candidates.rowCount() == 0
    assert module.btn_auto_search.isEnabled() is True
    assert module.last_report_path is None
    assert module.btn_save_report.isEnabled() is False
    assert module.btn_open_report.isEnabled() is False
    module.shutdown()


def test_weighting_change_clears_auto_candidates(qapp, tmp_workdir, monkeypatch):
    from modules.circuit_fit import ModCircuitFit

    rc = default_seed_circuits()[0]
    mapping = {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}
    z = rc.evaluate(_values(rc, mapping), FREQUENCY)
    path = _write_eis(tmp_workdir / "EIS-p-1.csv", FREQUENCY, z)

    def fast_search(freq, z_data, *, config=None, tau_hints=(), cancel_check=None):
        small = CircuitSearchConfig(
            weighting=(config.weighting if config is not None else "modulus"),
            max_rounds=0, max_evaluated=1, finalists=1,
            screen_starts=3, refine_starts=4,
        )
        return real_search_circuits(
            freq, z_data, config=small, seed_circuits=[rc],
            tau_hints=tau_hints, cancel_check=cancel_check,
        )

    monkeypatch.setattr(cf_ui, "search_circuits", fast_search)
    module = ModCircuitFit()
    assert module.lbl_weighting_hint.isHidden() is True
    assert module.load_file(str(path)) is True
    module._start_auto_search()
    _wait_for_worker(qapp, module, 30000)
    assert module.table_candidates.rowCount() == 1
    assert module.fit_result is not None
    assert module.last_report_path is not None

    module.dd_weighting.setCurrentIndex(module.dd_weighting.findData("uniform"))
    assert module.lbl_weighting_hint.isHidden() is False
    assert "Modulus" in module.lbl_weighting_hint.text()
    assert module.search_result is None
    assert module.table_candidates.rowCount() == 0
    assert module.fit_result is None
    assert module.btn_export_fit.isEnabled() is False
    assert module.btn_export_candidates.isEnabled() is False
    assert module.btn_auto_search.isEnabled() is True
    assert module.last_report_path is None
    assert module.btn_save_report.isEnabled() is False
    assert module.btn_open_report.isEnabled() is False
