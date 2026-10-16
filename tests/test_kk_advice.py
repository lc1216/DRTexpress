"""第三片 B：Lin-KK 残差趋势检验与"去掉哪几个点能通过"的建议。

现在的 Lin-KK 只回答"过不过"（相对残差 RMS ≤ 1%），但用户真正需要的是下一步：
* 残差是**随机散布**，还是随频率有**系统性趋势**（后者说明数据本身有问题，不是噪声）；
* 如果不过，**去掉哪几个点**能让它通过（并给出前后的 μ 值）。

要求：`lin_kk` 的成本不能变（趋势检验要便宜）；去点搜索必须**有上限**（不能每次都跑几十次）；
结论确定可复现。二者都不得改变既有的 PASS/FAIL 判据与残差约定（实验 − 模型、相对 |Z| 百分比）。
"""

import numpy as np
import pytest

from core.kk import lin_kk, residual_trend, suggest_point_drops


def _spectrum(n=45, noise=0.0005, seed=11):
    """干净的 Randles 型谱（K-K 合规）。"""
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 80.0 + 1j * w * 1e-4) + 1.0 / (1.0 / 150.0 + 1j * w * 1e-5)
    Z = Z + 1j * w * 5e-7
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z * (1.0 + noise * rng.standard_normal(Z.shape))
    return f, Z


def _with_spoiled_point(f, Z, index, factor=1.4):
    spoiled = Z.copy()
    spoiled[index] = spoiled[index] * factor
    return spoiled


# ---------------------------------------------------------------- 趋势检验
def test_clean_spectrum_has_no_systematic_trend():
    f, Z = _spectrum()
    result = lin_kk(f, Z)

    trend = residual_trend(result.freq, np.hypot(result.residual_re, result.residual_im)
                           / np.abs(result.z_kk) * 100.0)
    assert not trend["is_systematic"], trend
    assert abs(trend["rho"]) < 0.5 or trend["p_value"] > 0.05
    assert "趋势" in result.recommendation or "PASS" in result.recommendation


def test_frequency_dependent_violation_is_flagged_as_a_trend():
    """随频率增强的失真会留下系统性趋势 —— 这正是"数据本身有问题"的信号。"""
    f, Z = _spectrum(noise=0.0)
    # 低频端失真明显更强（模拟漂移/非稳态），ρ 应当清楚地越过判据
    drift = np.linspace(0.0, 0.8, f.size)
    spoiled = Z * (1.0 + drift * (Z.imag / np.abs(Z)) * 1j)

    result = lin_kk(f, spoiled)
    trend = residual_trend(result.freq, np.abs(result.residual_im) / np.abs(result.z_kk) * 100.0)

    assert trend["is_systematic"], trend
    assert abs(trend["rho"]) > 0.4
    assert "系统性趋势" in result.recommendation, result.recommendation


def test_recommendation_reports_failures_with_max_residual_location():
    f, Z = _spectrum()
    spoiled = _with_spoiled_point(f, Z, 12, factor=2.5)
    result = lin_kk(f, spoiled)

    assert not result.is_compliant
    assert "FAIL" in result.recommendation
    assert "f=" in result.recommendation or "Hz" in result.recommendation


# ---------------------------------------------------------------- 去点建议
def test_suggesting_drops_on_compliant_data_removes_nothing():
    f, Z = _spectrum()
    suggestion = suggest_point_drops(f, Z)

    assert suggestion["passed"] is True
    assert suggestion["n_dropped"] == 0
    assert suggestion["dropped_freqs"] == []


def test_suggestion_finds_the_offending_point_and_makes_it_pass():
    f, Z = _spectrum()
    index = 12
    spoiled = _with_spoiled_point(f, Z, index, factor=2.5)

    before = lin_kk(f, spoiled)
    suggestion = suggest_point_drops(f, spoiled, k_max=3)

    assert not before.is_compliant, "前提：坏点应当让检验不过"
    assert suggestion["passed"] is True, suggestion
    assert 1 <= suggestion["n_dropped"] <= 3
    dropped = np.asarray(suggestion["dropped_freqs"])
    assert np.any(np.isclose(dropped, f[index], rtol=0.2)), (dropped, f[index])
    assert suggestion["rms_after"] < suggestion["rms_before"]
    assert suggestion["rms_before"] == pytest.approx(before.rms_residual, rel=1e-9)


def test_suggestion_is_deterministic_and_bounded():
    f, Z = _spectrum()
    spoiled = _with_spoiled_point(f, Z, 20, factor=2.0)

    first = suggest_point_drops(f, spoiled, k_max=2)
    second = suggest_point_drops(f, spoiled, k_max=2)

    assert first["n_dropped"] == second["n_dropped"]
    assert first["dropped_freqs"] == second["dropped_freqs"]
    # 搜索次数必须有上限：每次最多 k_max 轮 + 1 次基线
    assert first["kk_calls"] <= 3 + 1


def test_suggestion_reports_when_it_cannot_fix_the_data():
    """坏点太多时应当如实说"去点也救不了"，而不是硬凑一个结论。"""
    f, Z = _spectrum(noise=0.0)
    rng = np.random.default_rng(3)
    ruined = Z * (1.0 + 0.4 * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)))

    suggestion = suggest_point_drops(f, ruined, k_max=2)

    assert suggestion["passed"] is False
    assert suggestion["reason"], suggestion


def test_trend_helper_handles_degenerate_inputs():
    freq = np.logspace(4, 0, 9)
    flat = np.zeros(9)
    assert residual_trend(freq, flat)["is_systematic"] is False
    with pytest.raises(ValueError):
        residual_trend(freq, np.zeros(5))


# ------------------------------------------------------------------ 接线层
def test_cli_inspect_reports_kk_verdict_and_suggestion(tmp_workdir, capsys):
    """`drtcli inspect` 现在是一次数据体检：给出 K-K 结论与可执行的去点建议。"""
    import drtcli

    f, Z = _spectrum()
    spoiled = _with_spoiled_point(f, Z, 12, factor=3.0)
    path = tmp_workdir / "EIS-p-1.csv"
    np.savetxt(path, np.column_stack([f, spoiled.real, spoiled.imag]), delimiter=",", fmt="%.17g")

    code = drtcli.main(["inspect", str(path)])
    out = capsys.readouterr().out

    assert code == drtcli.EXIT_OK
    assert "Lin-KK" in out and "FAIL" in out
    assert "结论" in out
    assert "建议去掉" in out or "去点" in out, out


def test_cli_inspect_stays_quiet_on_clean_data(tmp_workdir, capsys):
    import drtcli

    f, Z = _spectrum()
    path = tmp_workdir / "EIS-p-1.csv"
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")

    assert drtcli.main(["inspect", str(path)]) == drtcli.EXIT_OK
    out = capsys.readouterr().out
    assert "PASS" in out
    assert "建议去掉" not in out, "通过时不该给出多余的删除建议"


def test_single_module_logs_the_kk_conclusion(qapp):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    f, Z = _spectrum()
    module.data_state.freq = f
    module.data_state.Z_exp = Z
    logs = []
    module.log_ready.connect(logs.append)

    payload = {"kk": lin_kk(f, Z), "fit_residual": None}
    module._handle_kk_result(payload)

    assert any("K-K 结论" in message for message in logs), logs
