"""自动拟合分析报告：HTML 内容、图内嵌、诊断、选中候选与默认路径。"""

from dataclasses import replace

import numpy as np
import pytest

from core.circuit_dsl import C, Q, R, parallel, series
from core.circuit_report import (
    build_fit_report_html, default_report_path, write_fit_report,
)
from core.circuit_search import (
    CircuitSearchConfig, search_circuits,
)

FREQUENCY = np.logspace(5, -2, 45)


def _rc_case():
    node = series(R("Rs"), parallel(R("Rct"), C("Cdl")))
    mapping = {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}
    z = node.evaluate([mapping[spec.name] for spec in node.params], FREQUENCY)
    config = CircuitSearchConfig(
        max_rounds=0, max_evaluated=1, finalists=1,
        screen_starts=3, refine_starts=4,
    )
    result = search_circuits(FREQUENCY, z, config=config, seed_circuits=[node])
    return result


def test_report_has_summary_parameters_metrics_and_embedded_figures():
    result = _rc_case()
    best = result.best
    report = build_fit_report_html(
        result, 0, source_name="EIS-p-1.csv", generated_at="2026-12-25 12:00:00")

    assert "<!DOCTYPE html>" in report
    assert '<meta charset="utf-8">' in report
    assert "EIS 等效电路自动拟合分析报告" in report
    assert "EIS-p-1.csv" in report and "2026-12-25 12:00:00" in report
    assert best.formula in report
    for name in ("Rs", "Rct", "Cdl"):
        assert name in report
    for marker in ("R²", "RMSE", "chi2/dof", "BIC", "AICc", "Std. Error"):
        assert marker in report
    assert report.count("data:image/png;base64,") == 4
    assert 'alt="Equivalent circuit"' in report
    assert "等效电路原理图" in report
    assert "候选排名" in report
    assert "自动诊断未发现上述 flags" in report


def test_report_renders_diagnostics_and_rejects_invalid_selection():
    result = _rc_case()
    best = result.best
    flagged = replace(
        best, flags=("residual_structure", "high_correlation", "high_relative_error",
                     "low_frequency_tail_misfit"))
    flagged_result = replace(result, candidates=[flagged])
    report = build_fit_report_html(flagged_result, 0, source_name="EIS-p-1.csv")
    assert "residual_structure" in report
    assert "强 lag-1 自相关" in report
    assert "high_correlation" in report
    assert "参数强相关" in report
    assert "按 |Z| 归一化" in report
    assert "最低 20% 频率点" in report

    with pytest.raises(IndexError):
        build_fit_report_html(result, 99)
    failed = replace(best, result=None)
    with pytest.raises(ValueError):
        build_fit_report_html(replace(result, candidates=[failed]), 0)
    empty = replace(result, candidates=[])
    with pytest.raises(ValueError):
        build_fit_report_html(empty, 0)


def test_report_marks_selected_candidate_beyond_the_first():
    rc = series(R("Rs"), parallel(R("Rct"), C("Cdl")))
    rq = series(R("Rs"), parallel(R("Rct"), Q("Q1")))
    mapping = {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}
    z = rc.evaluate([mapping[spec.name] for spec in rc.params], FREQUENCY)
    config = CircuitSearchConfig(
        max_rounds=0, max_evaluated=2, finalists=1,
        screen_starts=3, refine_starts=4,
    )
    result = search_circuits(FREQUENCY, z, config=config, seed_circuits=[rc, rq])
    assert len(result.candidates) == 2
    report = build_fit_report_html(result, 1, source_name="EIS-p-1.csv")
    assert "所选候选 #2（不是搜索第一行）" in report
    assert 'class="selected"' in report


def test_write_fit_report_and_default_report_path(tmp_workdir):
    result = _rc_case()
    target = tmp_workdir / "nested" / "analysis_report.html"
    written = write_fit_report(
        result, 0, target, source_name="EIS-p-1.csv", generated_at="fixed-time")
    text = target.read_text(encoding="utf-8")
    assert written == str(target)
    assert "fixed-time" in text
    assert "EIS-p-1.csv" in text
    assert text.count("data:image/png;base64,") == 4

    source = tmp_workdir / "EIS-p-1.csv"
    assert default_report_path(source) == str(
        tmp_workdir / "EIS-p-1_EIS_Analysis_Report.html")
