"""T2.3（真 TV 正则化）与 T2.4（基函数罚项作用于 γ = Φθ）。

T2.3 背景：原 "TV Regularization" 只是 (1-α)·L2 + α·D1ᵀD1 的二次混合，全流程没有任何 L1 项；
当 Deriv_Order = 1st-order 时它与 "Standard L2" **逐位相同**（实测）。现改为对 |D1·γ| 做
IRLS 线性化，是真正的全变分罚。

T2.4 背景：基函数框架下未知量是权重 θ，而物理分布 γ = Φθ。原实现把平滑罚打在 θ 上，
并把 θ 当作 γ 返回/导出。现罚项为 ΦᵀLΦ，返回前做 γ = Φθ。
"""

import numpy as np
import pytest

import core.math_engine as eng
from core.config import DRTConfig
from core.inversion import invert


def _spectrum(n=45, noise=0.002, seed=7):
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


def _total_variation(gamma):
    return float(np.sum(np.abs(np.diff(gamma))))


# --------------------------------------------------------------- T2.3 真 TV
def test_tv_is_no_longer_identical_to_standard_l2():
    """回归钉子：1st-order 下 TV 与 Standard L2 曾经逐位相同。"""
    f, Z = _spectrum()
    tv = invert(f, Z, DRTConfig(reg_kernel="TV Regularization", deriv_order="1st-order",
                                sparsity_alpha=0.5))
    l2 = invert(f, Z, DRTConfig(reg_kernel="Standard L2", deriv_order="1st-order"))

    assert not np.allclose(tv.gamma, l2.gamma), "TV 仍与 L2 等价，说明 L1 项没有生效"


def test_tv_produces_a_less_oscillatory_distribution_than_l2():
    """同一 λ 下，真正的全变分罚必须换来更小的总变分（同时拟合不能崩）。"""
    f, Z = _spectrum()
    common = dict(use_gcv=False, lam_manual=0.02, deriv_order="1st-order")
    tv = invert(f, Z, DRTConfig(reg_kernel="TV Regularization", sparsity_alpha=0.8, **common))
    l2 = invert(f, Z, DRTConfig(reg_kernel="Standard L2", **common))

    assert _total_variation(tv.gamma) < _total_variation(l2.gamma), (
        f"TV(γ)={_total_variation(tv.gamma):.3f} 未小于 L2(γ)={_total_variation(l2.gamma):.3f}"
    )
    assert tv.diagnostics["r2"] > 0.95, f"TV 拟合质量崩了: {tv.diagnostics}"
    assert tv.diagnostics["tv_irls_iterations"] >= 2, "未执行 IRLS 迭代"


def test_tv_is_deterministic():
    f, Z = _spectrum()
    config = DRTConfig(reg_kernel="TV Regularization", sparsity_alpha=0.3)
    first = invert(f, Z, config)
    second = invert(f, Z, config)
    assert np.array_equal(first.gamma, second.gamma)


# ------------------------------------------------------- T2.4 基函数作用于 γ
@pytest.mark.parametrize("basis_type", ["Gaussian", "C4 Matern", "C2 Matern", "B-Splines", "Piecewise Linear"])
def test_basis_framework_returns_gamma_not_raw_coefficients(basis_type):
    """契约：γ = Φθ。离散网格下 θ 就是 γ；基函数下必须回变换。"""
    f, Z = _spectrum()
    config = DRTConfig(framework="Basis Functions", basis_type=basis_type,
                       use_L0=True, use_C0=True)
    result = invert(f, Z, config)

    phi, _ = eng.build_basis_matrix(result.tau, config.basis_type, config.rbf_shape, config.rbf_val)
    assert result.coefficients is not None
    assert not np.allclose(result.coefficients, result.gamma), f"{basis_type}: 未做 γ = Φθ 回变换"
    assert np.allclose(result.gamma, phi @ result.coefficients, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("basis_type", ["Gaussian", "C2 Matern", "B-Splines"])
def test_basis_framework_keeps_fit_quality(basis_type):
    """罚项换到 γ 空间后，数据拟合不能变差。"""
    f, Z = _spectrum()
    config = DRTConfig(framework="Basis Functions", basis_type=basis_type,
                       use_L0=True, use_C0=True)
    result = invert(f, Z, config)

    assert result.diagnostics["r2"] > 0.999, f"{basis_type}: {result.diagnostics}"
    assert (result.gamma >= 0).all(), "γ 出现负值"
    assert np.isfinite(result.gamma).all()


def test_basis_framework_penalty_acts_on_gamma():
    """在 γ 空间施加很强的平滑，应当显著压低 γ 的总变分（打在 θ 上做不到这一点）。"""
    f, Z = _spectrum()
    base = dict(framework="Basis Functions", basis_type="Gaussian", use_L0=True, use_C0=True,
                use_gcv=False, deriv_order="1st-order")
    light = invert(f, Z, DRTConfig(lam_manual=1e-6, **base))
    heavy = invert(f, Z, DRTConfig(lam_manual=1e-1, **base))

    assert _total_variation(heavy.gamma) < 0.25 * _total_variation(light.gamma), (
        f"强平滑未能显著压低 γ 的振荡: {_total_variation(heavy.gamma):.3f} vs {_total_variation(light.gamma):.3f}"
    )


def test_confidence_bounds_propagate_through_basis_matrix():
    """基函数框架下置信区间必须由系数协方差传播而来（且与 γ 同量纲、非负）。"""
    f, Z = _spectrum(noise=0.003)
    config = DRTConfig(framework="Basis Functions", basis_type="Gaussian",
                       use_L0=True, use_C0=True, ci_method="KKT Active Set")
    result = invert(f, Z, config)

    assert result.gamma_lower is not None and result.gamma_upper is not None
    assert (result.gamma_upper >= result.gamma_lower).all()
    assert (result.gamma_lower >= 0).all()

    # 注意：KKT 激活集只在少数 τ 点给出不确定度，用中位数会恒为 0；要看峰值处。
    width = result.gamma_upper - result.gamma_lower
    peak = int(np.argmax(result.gamma))
    assert width[peak] > 0, "峰值处的置信带宽度为 0，说明不确定度没有传播过来"
    assert np.max(width) < 10 * np.max(result.gamma), f"置信带宽度异常: {np.max(width)}"


def test_discrete_framework_coefficients_equal_gamma():
    """离散网格下 θ 与 γ 是同一个向量（保持既有语义）。"""
    f, Z = _spectrum()
    result = invert(f, Z, DRTConfig())
    assert np.array_equal(result.coefficients, result.gamma)
    assert result.diagnostics["elastic_net_l1_applied"] is True
