"""P3 自动建电路/选模核心：候选库、邻域、信息准则、诊断与搜索。"""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from core.circuit_dsl import C, Q, R, W, parallel, series
from core.circuit_search import (
    CircuitSearchConfig, characteristic_times, default_seed_circuits,
    diagnose_fit, export_search_candidates, information_criteria,
    neighbor_circuits, search_circuits,
)
from core.circuit_search import _count_elements
from core.circuit_fit import fit_network

FREQUENCY = np.logspace(5, -2, 50)


def _values(circuit, mapping):
    return [mapping[spec.name] for spec in circuit.params]


def _rc():
    node = series(R("Rs"), parallel(R("Rct"), C("Cdl")))
    return node, {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}


def test_catalogue_and_neighbors_are_unique_valid_and_bounded():
    seeds = default_seed_circuits()
    assert len(seeds) == 15
    assert len({circuit.structure for circuit in seeds}) == len(seeds)
    assert all(_count_elements(c) <= 6 and len(c.params) <= 10 for c in seeds)

    base = seeds[1]       # R(RQ)
    neighbors = neighbor_circuits(base, max_elements=6, max_parameters=10)
    origins = {origin for origin, _ in neighbors}
    assert {"add_L_series", "add_Q_series", "add_W_series",
            "add_RQ_branch", "q_to_c"} <= origins
    assert len({node.structure for _origin, node in neighbors}) == len(neighbors)
    assert all(_count_elements(node) <= 6 and len(node.params) <= 10
               for _origin, node in neighbors)
    assert all(len(node.params) == len({s.name for s in node.params})
               for _origin, node in neighbors)
    # 追加 R∥Q 支路后拓扑与种子库的两支路模型一致（即使参数名不同）。
    assert any(node.structure == seeds[2].structure
               for origin, node in neighbors if origin == "add_RQ_branch")

    limited = neighbor_circuits(seeds[2], max_elements=5, max_parameters=7)
    assert all(_count_elements(node) <= 5 and len(node.params) <= 7
               for _origin, node in limited)


def test_information_criteria_follow_the_bic_aicc_formulas():
    node, mapping = _rc()
    z = node.evaluate(_values(node, mapping), FREQUENCY)
    result = fit_network(FREQUENCY, z, node, max_starts=3)
    n_obs = 2 * len(result.freq)
    p = len(result.params)
    sse = result.chi2
    expected_bic = n_obs * math.log(sse / n_obs) + p * math.log(n_obs)
    expected_aicc = (n_obs * math.log(sse / n_obs) + 2 * p
                     + 2 * p * (p + 1) / (n_obs - p - 1))
    bic, aicc = information_criteria(result)
    assert bic == pytest.approx(expected_bic, rel=1e-12)
    assert aicc == pytest.approx(expected_aicc, rel=1e-12)


def test_diagnose_fit_flags_boundary_uncertainty_correlation_and_structure():
    node, mapping = _rc()
    z = node.evaluate(_values(node, mapping), FREQUENCY)
    result = fit_network(FREQUENCY, z, node, max_starts=3)
    assert diagnose_fit(result, node) == ()

    spec_by_name = {spec.name: spec for spec in node.params}
    boundary = replace(result, params={**result.params,
                                       "Cdl": spec_by_name["Cdl"].lower})
    assert "near_boundary" in diagnose_fit(boundary, node)

    huge_error = {name: max(abs(value), 1.0) * 10.0
                  for name, value in result.params.items()}
    assert "high_stderr" in diagnose_fit(replace(result, stderr=huge_error), node)
    assert "high_relative_error" in diagnose_fit(replace(result, rmse_rel=0.2), node)
    missing_error = dict(result.stderr)
    missing_error[next(iter(missing_error))] = float("nan")
    assert "stderr_unavailable" in diagnose_fit(
        replace(result, stderr=missing_error), node)

    p = len(result.params)
    assert "high_correlation" in diagnose_fit(
        replace(result, covariance=np.ones((p, p))), node)

    n = len(result.freq)
    trend = (0.01 * np.abs(result.z_exp)
             * np.linspace(1.0, -1.0, n)).astype(complex)
    structured = replace(result, residuals=trend)
    assert "residual_structure" in diagnose_fit(structured, node)

    tail_length = max(5, n // 5)
    low_order = np.argsort(result.freq)[:tail_length]
    tail_residuals = np.asarray(result.residuals, dtype=complex).copy()
    tail_residuals[low_order] = 0.05 * np.abs(result.z_exp[low_order])
    assert "low_frequency_tail_misfit" in diagnose_fit(
        replace(result, residuals=tail_residuals), node)


def test_characteristic_times_for_rc_rq_and_diffusion():
    circuit = series(R("R1"), parallel(R("R2"), C("C1")), parallel(R("R3"), Q("Q1")))
    r2, r3, c1, q1, alpha1 = 10.0, 20.0, 1e-3, 2e-4, 0.85
    params = {}
    for spec in circuit.params:
        params[spec.name] = {
            "R1": 1.0, "R2": r2, "R3": r3, "C1": c1,
            "Q1": q1, "alpha1": alpha1,
        }[spec.name]
    found = dict(characteristic_times(circuit, params))
    assert found["C1"] == pytest.approx(r2 * c1)
    assert found["Q1"] == pytest.approx((r3 * q1) ** (1.0 / alpha1))


def test_search_recovers_exact_rc_seed_and_ranks_by_bic():
    node, mapping = _rc()
    z = node.evaluate(_values(node, mapping), FREQUENCY)
    seed_rq = default_seed_circuits()[1]
    config = CircuitSearchConfig(
        max_rounds=0, max_evaluated=2, finalists=1,
        screen_starts=3, refine_starts=4,
    )
    result = search_circuits(FREQUENCY, z, config=config,
                             seed_circuits=[node, seed_rq])
    best = result.best
    assert best is not None
    assert best.structure == node.structure
    assert best.result.r2 == pytest.approx(1.0, abs=1e-8)
    assert best.delta_bic == pytest.approx(0.0)
    assert best.refined is True
    assert result.n_evaluated == 2 and result.n_refined == 1
    assert result.rounds_completed == 0
    assert result.candidates[0] is best
    assert all(c.delta_bic >= 0.0 for c in result.feasible_candidates)
    assert "seed" == best.origin
    assert best.formula == node.formula


def test_search_expands_to_find_a_missing_warburg_and_refines_it():
    target = series(R("Rs"), parallel(R("Rct"), Q("Q1")), W("W1"))
    q = 1e-3 ** 0.85 / 150.0
    mapping = {"Rs": 10.0, "Rct": 150.0, "Q1": q,
               "alpha1": 0.85, "sigma_w1": 25.0}
    clean = target.evaluate(_values(target, mapping), FREQUENCY)
    # 精确零残差时 BIC 的 log(SSE) 只在机器精度比较，额外的串联 CPE 也能数值上
    # 完全拟合；加入固定的小噪声让“真实拓扑”成为可检验的选择问题。
    rng = np.random.default_rng(42)
    z = clean * (1.0 + 0.005 * (rng.standard_normal(FREQUENCY.size)
                                + 1j * rng.standard_normal(FREQUENCY.size)))
    seed = series(R("Rs"), parallel(R("Rct"), Q("Q1")))
    config = CircuitSearchConfig(
        max_rounds=1, beam_width=1, max_evaluated=20,
        finalists=3, screen_starts=4, refine_starts=6,
    )
    result = search_circuits(FREQUENCY, z, config=config, seed_circuits=[seed])
    best = result.best
    assert best is not None
    assert best.structure == target.structure
    assert "add_W_series" in best.origin
    assert result.rounds_completed == 1
    assert result.n_evaluated > 1
    assert result.n_refined >= 1
    assert any(c.origin.startswith("r1:") for c in result.candidates)
    assert any("add_L_series" in c.origin for c in result.candidates)


def test_search_config_and_input_validation():
    with pytest.raises(ValueError):
        CircuitSearchConfig(loss="soft_l1")
    with pytest.raises(ValueError):
        CircuitSearchConfig(beam_width=0)
    with pytest.raises(ValueError):
        CircuitSearchConfig(weighting="bogus")

    node, mapping = _rc()
    z = node.evaluate(_values(node, mapping), FREQUENCY)
    with pytest.raises(ValueError):
        search_circuits([1.0, 2.0], [1 + 0j, 2 + 0j], seed_circuits=[node])
    with pytest.raises(TypeError):
        search_circuits(FREQUENCY, z, seed_circuits=["not a circuit"])
    with pytest.raises(TypeError):
        search_circuits(FREQUENCY, z, config={"max_rounds": 0})


def test_search_cancellation_keeps_partial_results_and_can_export_ranking(tmp_workdir):
    node, mapping = _rc()
    z = node.evaluate(_values(node, mapping), FREQUENCY)
    calls = {"count": 0}

    def cancel_after_two_checks():
        calls["count"] += 1
        return calls["count"] > 2

    config = CircuitSearchConfig(
        max_rounds=0, max_evaluated=4, finalists=1,
        screen_starts=3, refine_starts=4,
    )
    result = search_circuits(
        FREQUENCY, z, config=config,
        seed_circuits=[node, default_seed_circuits()[1]],
        cancel_check=cancel_after_two_checks,
    )
    assert result.stop_reason == "cancelled"
    assert result.n_evaluated == 2
    assert result.n_refined == 0
    assert len(result.candidates) == 2
    assert result.best is not None

    target = tmp_workdir / "candidates.csv"
    written = export_search_candidates(result, target)
    assert written == str(target)
    frame = pd.read_csv(target)
    assert len(frame) == 2
    assert {"Rank", "Circuit", "BIC", "Delta_BIC", "Flags",
            "Parameters"} <= set(frame.columns)
    assert frame.iloc[0]["Rank"] == 1
