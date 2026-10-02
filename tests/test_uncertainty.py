"""T4.1：解析后验可信区间（Bayesian Covariance）。

现有置信区间是 KKT 激活集（把协方差限制在"活跃"变量上、再取子块求逆）与残差 Bootstrap，
前者对阈值敏感、后者只做 15 次重采样。这里补上一条有明确统计含义的路径：

    线性高斯模型 + 高斯先验 N(0, (λL)⁻¹) 下的后验协方差 Σ = σ²·(AᵀA + λL)⁻¹

* 在 γ 空间给出 ±1.96σ 的可信带（基函数框架下经 ΦΣΦᵀ 传播）；
* 同时报告**有效自由度** γ_eff = n − λ·tr(H⁻¹L)，它是"数据究竟约束了多少个参数"的量度。

诚实边界：该区间来自**无约束**高斯后验，未考虑非负截断，是标准工程近似（与 DRTtools 的做法一致），
因此它是"可信区间"而不是严格的贝叶斯分位数。
"""

import numpy as np
import pytest

from core.config import DRTConfig
from core.inversion import invert


def _spectrum(noise=0.002, seed=7, n=45):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = (
        10.0
        + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5)
        + 1.0 / (1.0 / 200.0 + 1j * w * 1e-4)
        + 1j * w * 5e-7
    )
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z * (1.0 + noise * rng.standard_normal(Z.shape))
    return f, Z


def _widths(result, top=20):
    """只统计 γ 较大的那些点的带宽：其余点本来就该接近 0。"""
    width = result.gamma_upper - result.gamma_lower
    index = np.argsort(result.gamma)[-top:]
    return width[index]


def test_covariance_bounds_bracket_the_solution_and_are_non_negative():
    f, Z = _spectrum()
    result = invert(f, Z, DRTConfig(ci_method="Bayesian Covariance"))

    assert result.gamma_lower is not None and result.gamma_upper is not None
    assert (result.gamma_lower >= 0).all(), "可信下界出现负值"
    assert (result.gamma_upper >= result.gamma_lower).all()
    peak = int(np.argmax(result.gamma))
    assert result.gamma_lower[peak] <= result.gamma[peak] <= result.gamma_upper[peak], (
        "可信区间没有包住解本身"
    )
    assert (result.gamma_upper[peak] - result.gamma_lower[peak]) > 0


def test_stronger_prior_gives_tighter_credible_intervals():
    """先验越强（λ 越大），后验方差越小 —— 这是后验协方差的定义性行为。"""
    f, Z = _spectrum()
    weak = invert(f, Z, DRTConfig(ci_method="Bayesian Covariance", use_gcv=False, lam_manual=1e-6))
    strong = invert(f, Z, DRTConfig(ci_method="Bayesian Covariance", use_gcv=False, lam_manual=1e-2))

    assert np.median(_widths(strong)) < np.median(_widths(weak)), (
        f"强先验未收窄可信带: {np.median(_widths(strong)):.4g} vs {np.median(_widths(weak)):.4g}"
    )


def test_noisier_data_gives_wider_credible_intervals():
    f_clean, Z_clean = _spectrum(noise=0.0005)
    f_noisy, Z_noisy = _spectrum(noise=0.01, seed=3)
    config = DRTConfig(ci_method="Bayesian Covariance", use_gcv=False, lam_manual=1e-4)

    clean = invert(f_clean, Z_clean, config)
    noisy = invert(f_noisy, Z_noisy, config)

    assert np.median(_widths(noisy)) > np.median(_widths(clean)), (
        f"噪声更大却给出更窄的可信带: {np.median(_widths(noisy)):.4g} vs {np.median(_widths(clean)):.4g}"
    )


def test_effective_dof_is_reported_and_sane():
    f, Z = _spectrum()
    result = invert(f, Z, DRTConfig(ci_method="Bayesian Covariance"))

    assert "effective_dof" in result.diagnostics, result.diagnostics
    dof = result.diagnostics["effective_dof"]
    n_parameters = len(result.gamma) + 1  # DRT 块 + R_inf
    assert 0.0 < dof < n_parameters, f"有效自由度异常: {dof} / {n_parameters}"


def test_basis_framework_credible_band_is_in_gamma_space():
    """基函数框架下带宽必须经 Φ 传播，而不是直接把系数标准差当成 γ 的。

    注意：**网格边缘**（数据约束不到的位置）带宽会非常大，这是正确行为而不是缺陷——
    可信区间的价值恰恰在于显示"哪里没有数据支撑"。因此这里只对峰值处设量级界限。
    """
    f, Z = _spectrum()
    config = DRTConfig(framework="Basis Functions", basis_type="Gaussian",
                       use_L0=True, use_C0=True, ci_method="Bayesian Covariance")
    result = invert(f, Z, config)

    assert result.gamma_lower is not None
    width = result.gamma_upper - result.gamma_lower
    peak = int(np.argmax(result.gamma))

    assert np.isfinite(width).all(), "带宽出现非有限值"
    assert width[peak] > 0
    assert result.gamma_lower[peak] <= result.gamma[peak] <= result.gamma_upper[peak]
    # 峰值处（数据支撑充分）带宽应与 γ 同量级，不能出现把系数尺度当 γ 用的量级错位
    assert width[peak] < 10.0 * np.max(result.gamma), f"峰值处带宽量级异常: {width[peak]}"


def test_basis_framework_band_is_wide_where_data_cannot_constrain():
    """明确记录一个真实特性：缺乏数据约束的频段，可信区间会显著变宽。"""
    f, Z = _spectrum()
    config = DRTConfig(framework="Basis Functions", basis_type="Gaussian",
                       use_L0=True, use_C0=True, ci_method="Bayesian Covariance")
    result = invert(f, Z, config)

    width = result.gamma_upper - result.gamma_lower
    peak = int(np.argmax(result.gamma))
    assert np.max(width) > width[peak], (
        "所有点的带宽都小于峰值处带宽——这通常意味着协方差没有正确反映可辨识性"
    )


def test_ci_method_is_accepted_by_the_config_schema():
    for mode in ("Standard DRT", "Bayesian DRT"):
        config = DRTConfig(mode=mode, ci_method="Bayesian Covariance")
        assert config.validate() == [], (mode, config.validate())

    with pytest.raises(ValueError):
        DRTConfig(ci_method="Magic Interval").require_valid()


def test_covariance_bounds_are_deterministic():
    f, Z = _spectrum()
    config = DRTConfig(ci_method="Bayesian Covariance")
    first = invert(f, Z, config)
    second = invert(f, Z, config)
    assert np.array_equal(first.gamma_lower, second.gamma_lower)
    assert np.array_equal(first.gamma_upper, second.gamma_upper)
