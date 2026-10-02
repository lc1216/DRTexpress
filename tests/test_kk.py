"""T2.5：真正的 K-K 依从性检验（Lin-KK）。

背景：原实现算的是 `Z_exp − Z_fit`（实验 vs DRT 模型残差），只能反映"模型失配"，
**无法**验证因果性/线性/稳态性，却对外宣称是 K-K 检验。

Lin-KK（Schönleber 2014）的做法：用一串 RC（Voigt 网络）+ 可选电感去拟合实测谱——
这个模型按构造就是 K-K 合规的；若数据本身合规，足够密的 RC 网络能拟合到噪声水平，
残差出现系统性偏离才说明数据违反 K-K。
"""

import numpy as np
import pytest

from core.kk import lin_kk


def _rc_network_spectrum(tau_values, resistances, r_inf=10.0, inductance=0.0, n=60):
    """按构造 K-K 合规的谱：R_inf + Σ R_k/(1+jωτ_k) + jωL。"""
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = np.full_like(w, r_inf, dtype=complex)
    for tau, resistance in zip(tau_values, resistances):
        Z += resistance / (1.0 + 1j * w * tau)
    if inductance:
        Z += 1j * w * inductance
    return f, Z


def _randles(n=60, noise=0.0, seed=11):
    f, Z = _rc_network_spectrum([6e-4, 2e-2], [60.0, 200.0], r_inf=10.0, inductance=5e-7, n=n)
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z * (1.0 + noise * rng.standard_normal(Z.shape))
    return f, Z


def test_kk_compliant_spectrum_is_accepted():
    f, Z = _randles(noise=0.002)
    result = lin_kk(f, Z)

    assert result.is_compliant, f"合规谱被判为不合规: {result.rms_residual:.4f}%"
    assert result.rms_residual < result.tolerance
    assert np.allclose(result.z_kk, Z, rtol=0.02), "KK 模型未能重建实验谱"


def test_a_pure_rc_network_is_reproduced_almost_exactly():
    """最强金标：τ 恰好落在网格上、无噪声时，残差应远低于阈值。

    注意这里不会到机器精度：τ 网格是 log 均匀的，两个极点只是落在网格上而非"精确可表示"，
    实际残差量级 ~1e-3 %，比 1% 阈值低三个数量级。
    """
    f, Z = _rc_network_spectrum([1e-3, 1e-2], [50.0, 150.0], r_inf=12.0, n=50)
    result = lin_kk(f, Z, points_per_decade=20)

    assert result.rms_residual < 0.01, f"构造性合规的谱残差过大: {result.rms_residual}"
    assert result.is_compliant
    assert result.R_0 == pytest.approx(12.0, rel=0.05), "串联电阻未被正确还原"


def test_fitted_inductance_has_the_right_unit():
    """解析金标：谱里含 5e-7 H 时，拟合出的电感必须就是 5e-7 H（曾因 ×ω_max 差 6 个数量级）。"""
    f, Z = _rc_network_spectrum([6e-4, 2e-2], [60.0, 200.0], r_inf=10.0, inductance=5e-7, n=60)
    result = lin_kk(f, Z, points_per_decade=20)
    assert result.L == pytest.approx(5e-7, rel=0.15), f"电感单位错误: L = {result.L:.4e} H"


def test_non_kk_spectrum_is_flagged():
    """把虚部整体放大 1.5 倍会破坏 K-K 关系，必须被判为不合规。"""
    f, Z = _randles()
    broken = Z.real + 1.5j * Z.imag

    result = lin_kk(f, broken)

    assert not result.is_compliant, f"非 K-K 数据未被识别: {result.rms_residual:.4f}%"
    assert result.rms_residual > result.tolerance


def test_real_part_distortion_is_flagged():
    f, Z = _randles()
    result = lin_kk(f, 1.2 * Z.real + 1j * Z.imag)
    assert result.rms_residual > result.tolerance, "实部失真未被识别"


def test_sign_flip_alone_is_not_a_kk_violation():
    """明确 Lin-KK 的能力边界：它检验实虚部之间的**内部一致性**，不是物理合理性。

    把虚部整体反号得到的是另一个因果系统的阻抗，仍然 K-K 合规（可被电感项吸收），
    因此不该被判为违反——真正能抓到的是实虚部关系被破坏（如 ×1.5、实部失真）。
    """
    f, Z = _randles()
    result = lin_kk(f, Z.real - 1j * np.abs(Z.imag))
    assert result.is_compliant, (
        f"整体反号不是 K-K 违反，却被判为不合规（rms={result.rms_residual:.4f}%）——"
        "这会误导用户把接线极性问题当成因果性问题"
    )


def test_relative_residuals_are_normalised_by_the_local_impedance():
    f, Z = _randles()
    result = lin_kk(f, Z)
    magnitude = np.abs(Z)
    assert np.allclose(result.relative_re, (Z.real - result.z_kk.real) / magnitude * 100.0)
    assert np.allclose(result.relative_im, (Z.imag - result.z_kk.imag) / magnitude * 100.0)


def test_residual_sign_convention_is_measured_minus_model():
    """残差符号必须明确：experiment − model（下游归一化与绘图都依赖它）。"""
    f, Z = _randles()
    result = lin_kk(f, Z)
    assert np.allclose(result.residual_re, Z.real - result.z_kk.real)
    assert np.allclose(result.residual_im, Z.imag - result.z_kk.imag)


def test_frequency_band_is_respected():
    f, Z = _randles()
    result = lin_kk(f, Z, f_min=1.0, f_max=1e4)

    assert result.freq.max() <= 1e4 and result.freq.min() >= 1.0
    assert result.n_points == len(result.freq)
    assert result.n_points < len(f)


def test_small_band_raises_instead_of_silently_ignoring():
    f, Z = _randles()
    with pytest.raises(ValueError):
        lin_kk(f, Z, f_min=1e-9, f_max=1e-10)


def test_result_exposes_model_parameters_that_must_be_physical():
    f, Z = _randles()
    result = lin_kk(f, Z)

    assert result.R_0 >= 0.0, "串阻不可为负"
    assert result.L >= 0.0, "电感不可为负"
    assert result.n_elements >= 10
    assert result.tolerance == pytest.approx(1.0)


def test_inductance_can_be_disabled():
    f, Z = _randles()
    with_l = lin_kk(f, Z, use_inductance=True)
    without_l = lin_kk(f, Z, use_inductance=False)

    assert with_l.L > 0
    assert without_l.L == 0.0
    assert with_l.rms_residual <= without_l.rms_residual + 1e-9, (
        "高频感抗存在时，带电感项的模型不应更差"
    )
