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


# ------------------------------------------------ 后验抽样与 wild bootstrap
def test_posterior_sampling_gives_valid_and_reproducible_intervals():
    f, Z = _spectrum()
    config = DRTConfig(ci_method="Bayesian Posterior Sampling")

    first = invert(f, Z, config)
    second = invert(f, Z, config)

    assert first.gamma_lower is not None
    assert (first.gamma_lower >= 0).all() and (first.gamma_upper >= first.gamma_lower).all()
    peak = int(np.argmax(first.gamma))
    assert first.gamma_lower[peak] <= first.gamma[peak] <= first.gamma_upper[peak]
    # 固定种子 → 必须逐位可复现
    assert np.array_equal(first.gamma_lower, second.gamma_lower)
    assert np.array_equal(first.gamma_upper, second.gamma_upper)
    assert first.diagnostics.get("posterior_draws"), first.diagnostics


def test_posterior_sampling_intervals_are_asymmetric_where_clipping_bites():
    """截断到非负之后，区间不应再是关于解对称的——这正是抽样相对 ±1.96σ 的价值。"""
    f, Z = _spectrum()
    result = invert(f, Z, DRTConfig(ci_method="Bayesian Posterior Sampling"))

    width_up = result.gamma_upper - result.gamma
    width_down = result.gamma - result.gamma_lower
    # 找到解本身接近 0、但上界明显大于 0 的点：这些点必然非对称
    clamped = (result.gamma < 1e-9) & (result.gamma_upper > 1e-6)
    assert clamped.any(), "没有出现被截断的点，无法检验非对称性"
    assert (width_up[clamped] > width_down[clamped]).all(), "截断点的区间仍是对称的"
    assert (result.gamma_lower[clamped] == 0).all()


def test_posterior_sampling_agrees_with_the_analytic_covariance():
    """两条独立实现（解析协方差 vs 抽样分位数）在未被截断处应当一致。"""
    f, Z = _spectrum()
    analytic = invert(f, Z, DRTConfig(ci_method="Bayesian Covariance"))
    sampled = invert(f, Z, DRTConfig(ci_method="Bayesian Posterior Sampling"))

    analytic_width = analytic.gamma_upper - analytic.gamma_lower
    sampled_width = sampled.gamma_upper - sampled.gamma_lower
    peak = int(np.argmax(analytic.gamma))

    ratio = sampled_width[peak] / analytic_width[peak]
    assert 0.85 < ratio < 1.15, f"抽样与解析带宽不一致: 比值 {ratio:.3f}"


def test_posterior_sampling_narrows_with_a_stronger_prior():
    f, Z = _spectrum()
    weak = invert(f, Z, DRTConfig(ci_method="Bayesian Posterior Sampling",
                                  use_gcv=False, lam_manual=1e-6))
    strong = invert(f, Z, DRTConfig(ci_method="Bayesian Posterior Sampling",
                                    use_gcv=False, lam_manual=1e-2))
    assert np.median(_widths(strong)) < np.median(_widths(weak))


@pytest.mark.slow
def test_wild_bootstrap_produces_valid_bounds_and_widens_with_noise():
    f_clean, Z_clean = _spectrum(noise=0.0005)
    f_noisy, Z_noisy = _spectrum(noise=0.01, seed=11)
    config = DRTConfig(ci_method="Bootstrap Wild", use_gcv=False, lam_manual=1e-4)

    clean = invert(f_clean, Z_clean, config)
    noisy = invert(f_noisy, Z_noisy, config)

    assert (clean.gamma_lower >= 0).all() and (clean.gamma_upper >= clean.gamma_lower).all()
    peak = int(np.argmax(clean.gamma))
    assert clean.gamma_lower[peak] <= clean.gamma[peak] <= clean.gamma_upper[peak]
    assert np.median(_widths(noisy)) > np.median(_widths(clean))
    assert clean.diagnostics.get("bootstrap_rounds"), clean.diagnostics


@pytest.mark.slow
def test_wild_bootstrap_is_deterministic():
    f, Z = _spectrum()
    config = DRTConfig(ci_method="Bootstrap Wild")
    first = invert(f, Z, config)
    second = invert(f, Z, config)
    assert np.array_equal(first.gamma_lower, second.gamma_lower)
    assert np.array_equal(first.gamma_upper, second.gamma_upper)


def test_new_ci_methods_are_accepted_by_the_config_schema():
    assert DRTConfig(ci_method="Bootstrap Wild").validate() == []
    assert DRTConfig(ci_method="Bayesian Posterior Sampling").validate() == []
    # 贝叶斯模式下不应提供 wild bootstrap（它的解算路径不同）
    assert DRTConfig(mode="Bayesian DRT", ci_method="Bootstrap Wild").validate()


# ------------------------------------------------ σ² 有效自由度校正（回归钉子）
def _spectrum_plain(n=45):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = (10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5)
         + 1.0 / (1.0 / 200.0 + 1j * w * 1e-4) + 1j * w * 5e-7)
    rng = np.random.default_rng(7)
    return f, Z * (1.0 + 0.002 * rng.standard_normal(Z.shape))


def _spectrum_with_known_noise(noise_std=0.2, seed=5, n=45):
    """在 Z 的实部与虚部上叠加**已知标准差**的噪声，用于检验噪声方差估计。"""
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / 200.0 + 1j * w * 1e-4)
    rng = np.random.default_rng(seed)
    Z = Z + noise_std * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return f, Z, noise_std ** 2


def test_noise_variance_uses_effective_degrees_of_freedom():
    """朴素估计 RSS/max(N−n_params,1) 在欠定系统上会把分母钳到 1（实测偏大 60 倍）。

    这里用**已知噪声**的数据检验：校正后的 σ² 必须比朴素值更接近真值。
    """
    f, Z, sigma_true = _spectrum_with_known_noise()
    result = invert(f, Z, DRTConfig(ci_method="Bayesian Covariance"))

    raw = result.diagnostics["noise_sigma_sq_raw"]
    corrected = result.diagnostics["noise_sigma_sq"]

    assert corrected < raw, f"校正后应更小: {corrected} vs {raw}"
    assert raw / corrected > 5.0, f"欠定系统的朴素估计应明显偏大: 比值 {raw / corrected:.1f}"
    assert abs(corrected - sigma_true) < abs(raw - sigma_true), (
        f"校正值未更接近真值 σ²={sigma_true}: 校正 {corrected:.4g} / 朴素 {raw:.4g}"
    )
    assert result.diagnostics["noise_effective_dof"] > 0


def test_interval_paths_agree_within_an_order_of_magnitude():
    """曾经三条路径的带宽差到 48 倍（σ² 未校正）。

    现在要求 Covariance 与边缘化路径的带宽在同一量级内（实测约 2.2 倍）；
    修复前是 11.2 倍，会被这条测试挡住。
    """
    f, Z = _spectrum_plain()

    def median_width(result):
        index = np.argsort(result.gamma)[-20:]
        return float(np.median((result.gamma_upper - result.gamma_lower)[index]))

    covariance = invert(f, Z, DRTConfig(ci_method="Bayesian Covariance"))
    marginal = invert(f, Z, DRTConfig(ci_method="Marginalized Lambda (Evidence)"))

    ratio = median_width(covariance) / median_width(marginal)
    assert 1.0 <= ratio < 5.0, f"Covariance 与边缘化带宽量级不一致: {ratio:.2f}x"
