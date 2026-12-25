"""P2：任意 DSL 电路的通用拟合（初值、warm start、标准误差、输入校验）。"""

import numpy as np
import pytest

from core.circuit_dsl import C, L, Q, R, W, Wo, Ws, parallel, series
from core.circuit_fit import fit_network

FREQUENCY = np.logspace(5, -2, 60)


def _values(node, mapping):
    return [mapping[spec.name] for spec in node.params]


def _fit(node, mapping, **kwargs):
    z = node.evaluate(_values(node, mapping), FREQUENCY)
    return fit_network(FREQUENCY, z, node, **kwargs)


def _assert_params(result, mapping, rel=1e-3):
    assert set(result.params) == set(mapping)
    for name, value in mapping.items():
        assert result.params[name] == pytest.approx(value, rel=rel), name


def test_generic_fit_recovers_ideal_rc_from_automatic_initial_guesses():
    node = series(R("Rs"), parallel(R("Rct"), C("Cdl")))
    mapping = {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}

    result = _fit(node, mapping)

    assert result.success is True
    assert result.r2 == pytest.approx(1.0, abs=1e-8)
    assert result.dof == 2 * len(FREQUENCY) - 3
    assert result.n_starts > 1
    assert result.model_key == node.formula
    assert [spec.name for spec in result.model.params] == [
        spec.name for spec in node.params]
    assert result.derived == {}
    assert result.derived_rows() == []
    _assert_params(result, mapping)
    for name in mapping:
        assert np.isfinite(result.stderr[name]) and result.stderr[name] >= 0.0
    assert "Rs" in "\n".join(result.summary_lines())
    values = [result.params[spec.name] for spec in result.model.params]
    # 用 result.model 以 omega 约定重算拟合曲线，确认通用结果模型的 evaluator 可用。
    with np.errstate(all="ignore"):
        z_model = result.model.evaluate(values, 2.0 * np.pi * FREQUENCY)
    np.testing.assert_allclose(z_model, result.z_fit, rtol=1e-12, atol=1e-12)


def test_generic_fit_recovers_cpe_and_two_branch_networks():
    q1 = (1e-3 ** 0.85) / 150.0
    one = series(R("Rs"), parallel(R("Rct"), Q("Q1")))
    one_mapping = {"Rs": 10.0, "Rct": 150.0, "Q1": q1, "alpha1": 0.85}
    _assert_params(_fit(one, one_mapping), one_mapping)

    q2 = (1e-4 ** 0.90) / 60.0
    q3 = (5e-3 ** 0.75) / 120.0
    two = series(R("Rs"), parallel(R("R1"), Q("Q1")), parallel(R("R2"), Q("Q2")))
    two_mapping = {"Rs": 8.0, "R1": 60.0, "Q1": q2, "alpha1": 0.90,
                   "R2": 120.0, "Q2": q3, "alpha2": 0.75}
    result = _fit(two, two_mapping)
    assert result.n_starts > 1
    _assert_params(result, two_mapping)


def test_generic_fit_handles_inductor_and_semi_infinite_warburg():
    q = (1e-3 ** 0.85) / 150.0
    base = {"Rs": 10.0, "Rct": 150.0, "Q1": q, "alpha1": 0.85}

    inductor = series(R("Rs"), L("L0"), parallel(R("Rct"), Q("Q1")))
    mapping = dict(base, L0=1e-5)
    _assert_params(_fit(inductor, mapping), mapping)

    warburg = series(R("Rs"), parallel(R("Rct"), Q("Q1")), W("W1"))
    mapping = dict(base, sigma_w1=25.0)
    _assert_params(_fit(warburg, mapping), mapping)


def test_generic_fit_handles_finite_length_and_finite_space_warburg():
    q = (1e-3 ** 0.85) / 150.0
    base = {"Rs": 10.0, "Rct": 150.0, "Q1": q, "alpha1": 0.85,
            "R_D1": 40.0, "tau_D1": 0.01}
    for factory in (Ws, Wo):
        node = series(R("Rs"), parallel(R("Rct"), Q("Q1")), factory("D1"))
        result = _fit(node, base)
        assert result.r2 == pytest.approx(1.0, abs=1e-8)
        _assert_params(result, base)


def test_warm_start_and_tau_hints_use_explicit_first_start():
    node = series(R("Rs"), parallel(R("Rct"), C("Cdl")))
    mapping = {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}
    z = node.evaluate(_values(node, mapping), FREQUENCY)

    guess = {"Rs": 9.0, "Rct": 140.0, "Cdl": 1.8e-4}
    result = fit_network(FREQUENCY, z, node, initial_params=guess, max_starts=1)
    assert result.n_starts == 1
    _assert_params(result, mapping)
    for name, value in guess.items():
        assert result.initial_params[name] == pytest.approx(value)

    sequence = [guess[spec.name] for spec in node.params]
    sequential = fit_network(FREQUENCY, z, node, initial_params=sequence, max_starts=1)
    assert sequential.n_starts == 1
    _assert_params(sequential, mapping)

    hinted = fit_network(FREQUENCY, z, node, tau_hints=[150.0 * 2e-4], max_starts=1)
    assert hinted.n_starts == 1
    assert hinted.r2 == pytest.approx(1.0, abs=1e-8)


def test_generic_fit_cleans_invalid_points_and_rejects_bad_input():
    node = series(R("Rs"), parallel(R("Rct"), C("Cdl")))
    mapping = {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}
    z = node.evaluate(_values(node, mapping), FREQUENCY)

    bad_freq = np.concatenate([[0.0, -1.0, np.nan], FREQUENCY])
    bad_z = np.concatenate([[1 + 1j, 2 + 2j, 3 + 3j], z])
    cleaned = fit_network(bad_freq, bad_z, node)
    assert len(cleaned.freq) == len(FREQUENCY)
    assert cleaned.r2 == pytest.approx(1.0, abs=1e-8)

    with pytest.raises(ValueError):
        fit_network([1.0, 2.0], [1 + 0j, 2 + 0j], node)
    with pytest.raises(ValueError):
        fit_network(FREQUENCY, z, node, weighting="bogus")
    with pytest.raises(TypeError):
        fit_network(FREQUENCY, z, "not a circuit")
    with pytest.raises(ValueError):
        fit_network(FREQUENCY, z, node, initial_params={"NoSuchParam": 1.0})
    with pytest.raises(ValueError):
        fit_network(FREQUENCY, z, node, initial_params=[1.0, 2.0])
    with pytest.raises(ValueError):
        fit_network(FREQUENCY, z, node, max_starts=0)
