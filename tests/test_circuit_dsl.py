"""电路 DSL：元件闭式公式、串并联求值、规范化与旧四模型等价性。"""

import numpy as np
import pytest

from core.circuit_dsl import (
    C, L, Q, R, W, Wo, Ws, parallel, series,
)
from core.circuit_fit import CIRCUIT_MODELS


def _values(node, mapping):
    return [mapping[spec.name] for spec in node.params]


def _assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_every_element_impedance_matches_its_closed_form():
    freq = np.array([1.0, 10.0, 1e3, 1e5])
    omega = 2.0 * np.pi * freq
    cases = [
        (R("R1"), [12.5], np.full(freq.shape, 12.5 + 0.0j)),
        (C("C1"), [2e-4], 1.0 / (1j * omega * 2e-4)),
        (L("L1"), [3e-5], 1j * omega * 3e-5),
        (Q("Q1"), [4e-5, 0.82], 1.0 / (4e-5 * np.power(1j * omega, 0.82))),
        (W("W1"), [25.0], 25.0 / np.sqrt(1j * omega)),
        (Ws("D1"), [40.0, 0.01],
         40.0 * np.tanh(np.sqrt(1j * omega * 0.01)) / np.sqrt(1j * omega * 0.01)),
        (Wo("D2"), [30.0, 0.02],
         30.0 / (np.tanh(np.sqrt(1j * omega * 0.02)) * np.sqrt(1j * omega * 0.02))),
    ]
    for node, values, expected in cases:
        _assert_close(node.evaluate(values, freq), expected)


def test_series_and_parallel_impedance_add_correctly():
    r = R("R1")
    c = C("C1")
    q = Q("Q1")
    mapping = {"R1": 10.0, "C1": 2e-4, "Q1": 1e-4, "alpha1": 0.8}
    freq = np.logspace(5, -2, 21)
    omega = 2.0 * np.pi * freq
    z_r = np.full(freq.shape, 10.0 + 0.0j)
    z_c = 1.0 / (1j * omega * 2e-4)
    z_q = 1.0 / (1e-4 * np.power(1j * omega, 0.8))

    series_node = series(r, c)
    parallel_node = parallel(r, parallel(c, q))
    _assert_close(series_node.evaluate(_values(series_node, mapping), freq), z_r + z_c)
    _assert_close(parallel_node.evaluate(_values(parallel_node, mapping), freq),
                  1.0 / (1.0 / z_r + 1.0 / z_c + 1.0 / z_q))


def test_series_and_parallel_are_flattened_sorted_and_deduplicated_by_formula():
    a, b, c = R("R1"), C("C1"), R("R2")
    left = series(a, series(b, c))
    right = series(c, b, a)
    assert len(left.children) == 3
    assert left == right
    assert left.canonical == right.canonical
    assert left.formula == right.formula

    p_left = parallel(a, parallel(b, c))
    p_right = parallel(c, a, b)
    assert len(p_left.children) == 3
    assert p_left == p_right
    assert p_left.canonical == p_right.canonical

    # 只换参数名不改变拓扑结构 signature，但 canonical 会不同（参数名在 canonical 中）。
    renamed = series(R("Rz"), C("Cy"))
    original = series(R("Ra"), C("Cb"))
    assert renamed.structure == original.structure
    assert renamed.canonical != original.canonical
    # 单子节点辅助函数直接返回子节点。
    assert series(a) is a
    assert parallel(a) is a


def test_duplicate_parameter_names_are_rejected():
    with pytest.raises(ValueError, match="唯一|重复"):
        series(R("R1"), R("R1"))
    with pytest.raises(ValueError, match="唯一|重复"):
        parallel(Q("Q1"), Q("Q1"))


def test_factory_parameter_names_and_bounds():
    assert [spec.name for spec in Q("Q1").params] == ["Q1", "alpha1"]
    assert [spec.name for spec in Q("Qct").params] == ["Qct", "alpha_Qct"]
    assert [spec.name for spec in W("W1").params] == ["sigma_w1"]
    assert [spec.name for spec in W("Wdiff").params] == ["sigma_Wdiff"]
    assert [spec.name for spec in Ws("D1").params] == ["R_D1", "tau_D1"]
    assert [spec.name for spec in Wo("D2").params] == ["R_D2", "tau_D2"]

    alpha_spec = Q("Q1").params[1]
    assert alpha_spec.log_scale is False
    assert alpha_spec.lower == pytest.approx(0.1)
    assert alpha_spec.upper == pytest.approx(1.0)
    for node in (R("R1"), C("C1"), L("L1"), Q("Q1"), W("W1"), Ws("D1"), Wo("D2")):
        for spec in node.params:
            assert spec.lower < spec.upper
            assert spec.log_scale == (spec.name not in ("alpha1",))
            if spec.log_scale:
                assert spec.lower > 0


def test_evaluate_rejects_bad_frequency_and_wrong_value_count():
    node = R("R1")
    with pytest.raises(ValueError):
        node.evaluate([10.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        node.evaluate([10.0], [1.0, -1.0])
    with pytest.raises(ValueError):
        node.evaluate([10.0, 12.0], [1.0])


def test_dsl_reproduces_existing_four_model_formulas():
    freq = np.logspace(5, -2, 13)
    omega = 2.0 * np.pi * freq

    def legacy(key, mapping):
        model = CIRCUIT_MODELS[key]
        return model.evaluate([mapping[spec.name] for spec in model.params], omega)

    # R(RC)
    rc = series(R("Rs"), parallel(R("Rct"), C("Cdl")))
    m_rc = {"Rs": 10.0, "Rct": 150.0, "Cdl": 2e-4}
    _assert_close(rc.evaluate(_values(rc, m_rc), freq), legacy("R(RC)", m_rc))

    # R(RQ)：DSL 直接使用标准 CPE 参数 Q；与旧 τ 参数化等价需 Q = τ^α / Rct
    rq = series(R("Rs"), parallel(R("Rct"), Q("Q1")))
    m_rq = {"Rs": 10.0, "Rct": 150.0, "tau": 1e-3, "alpha": 0.85}
    m_rq_dsl = {"Rs": 10.0, "Rct": 150.0, "Q1": 1e-3 ** 0.85 / 150.0, "alpha1": 0.85}
    _assert_close(rq.evaluate(_values(rq, m_rq_dsl), freq), legacy("R(RQ)", m_rq))

    # R(RQ)(RQ)
    two = series(R("Rs"), parallel(R("R1"), Q("Q1")), parallel(R("R2"), Q("Q2")))
    m_two = {"Rs": 8.0, "R1": 60.0, "tau1": 1e-4, "alpha1": 0.90,
             "R2": 120.0, "tau2": 5e-3, "alpha2": 0.75}
    m_two_dsl = {"Rs": 8.0, "R1": 60.0, "Q1": 1e-4 ** 0.90 / 60.0, "alpha1": 0.90,
                 "R2": 120.0, "Q2": 5e-3 ** 0.75 / 120.0, "alpha2": 0.75}
    _assert_close(two.evaluate(_values(two, m_two_dsl), freq), legacy("R(RQ)(RQ)", m_two))

    # R(RQ)W
    warp = series(R("Rs"), parallel(R("Rct"), Q("Q1")), W("W1"))
    m_w = {"Rs": 10.0, "Rct": 150.0, "tau": 1e-3, "alpha": 0.85, "sigma_w": 25.0}
    m_w_dsl = {"Rs": 10.0, "Rct": 150.0, "Q1": 1e-3 ** 0.85 / 150.0,
               "alpha1": 0.85, "sigma_w1": 25.0}
    _assert_close(warp.evaluate(_values(warp, m_w_dsl), freq), legacy("R(RQ)W", m_w))
