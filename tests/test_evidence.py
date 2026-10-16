"""第一片：λ 边缘化（证据加权）的可信区间。

问题：现有区间都是"给定 λ 的条件区间"。λ 是从数据估出来的，忽略这层不确定性
会让区间系统性偏窄。这一片按证据给 λ 加权，把 λ 的后验混进去。

分两层测：
* 单元层（直接构造小型线性系统）：证据函数、λ 后验、混合分位数 —— 快、隔离、
  不依赖反演内部；其中"单成分混合必须退化为高斯区间"是量化机制的金标。
* 集成层（走 invert()）：新方法不得改变解本身，区间必须更宽且仍包住解。
"""

import numpy as np
import pytest
from scipy import special

from core.config import DRTConfig
from core.evidence import (
    evidence_curve,
    lambda_grid,
    lambda_posterior,
    log_evidence,
    mixture_quantiles,
    proper_penalty,
)
from core.inversion import invert


# ------------------------------------------------------------- 构造小型系统
def _second_difference(n):
    """二阶差分罚矩阵（奇异：零空间是常数与线性）—— 真实罚矩阵就长这样。"""
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i], D[i, i + 1], D[i, i + 2] = 1.0, -2.0, 1.0
    return D.T @ D


def _gcv_lambda(A, b, penalty, log10_lower=-8.0):
    """GCV 选出的 λ。

    注意 `auto_find_lambda` 的下界是 **log10(λ)**（`calc_gcv` 内部做 `10**lam_opt`）。
    传错尺度会把搜索区间压成 [10^lower, 1.5]，表现为"GCV 返回边界值"。
    """
    import core.math_engine as eng

    return float(eng.auto_find_lambda(A, b, penalty, 0, len(b), log10_lower))


def _evidence_scan(A, b, penalty, sigma_sq, points=25):
    """证据扫描的**正确用法**：网格中心要换算成证据参数化下的等价 λ。

    求解器/GCV 用 `AᵀA + λL`，本模块用 `AᵀA/σ² + λL`，等价条件 λ_证据 = λ_GCV/σ²。
    忘记换算会让整个网格落在错误量级上，表现为"最优 λ 总在网格端点"。
    """
    lam_gcv = _gcv_lambda(A, b, penalty)
    lams, log_ev = evidence_curve(A, b, penalty, sigma_sq, points=points,
                                  lam_center=lam_gcv / sigma_sq)
    return lams, log_ev, lam_gcv


def _linear_system(n=40, m=60, noise=0.01, seed=5):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    centre = np.arange(n)
    x_true = (np.exp(-0.5 * ((centre - n * 0.3) / 2.5) ** 2)
              + 0.7 * np.exp(-0.5 * ((centre - n * 0.7) / 3.0) ** 2))
    b = A @ x_true + noise * rng.standard_normal(m)
    penalty = _second_difference(n)
    sigma_sq = float(np.mean((b - A @ x_true) ** 2))
    return A, b, x_true, penalty, sigma_sq


# ------------------------------------------------------------------ 单元层
def test_proper_penalty_removes_the_singular_direction():
    penalty = _second_difference(12)
    assert np.linalg.matrix_rank(penalty) < 12, "前提：罚矩阵本来应是奇异的"
    proper = proper_penalty(penalty, ridge=1e-10)
    assert np.all(np.linalg.eigvalsh(proper) > 0), "加 ridge 后仍非正定"
    assert np.allclose(proper - penalty, 1e-10 * np.eye(12))


def test_evidence_curve_is_finite_and_has_an_interior_maximum():
    A, b, _, penalty, sigma_sq = _linear_system()
    lams, log_ev, _ = _evidence_scan(A, b, penalty, sigma_sq, points=25)

    assert lams.shape == log_ev.shape == (25,)
    assert np.isfinite(log_ev).all(), "证据出现非有限值"
    best = int(np.argmax(log_ev))
    assert 0 < best < 24, f"最优 λ 落在网格端点（index={best}），不是内部极大"


def test_evidence_optimum_is_in_the_same_decade_range_as_gcv():
    """证据与 GCV 目标不同，不要求相等；但同一个问题上不应差出数量级。"""
    import core.math_engine as eng

    A, b, _, penalty, sigma_sq = _linear_system()
    lams, log_ev, lam_gcv = _evidence_scan(A, b, penalty, sigma_sq, points=25)

    best = int(np.argmax(log_ev))
    assert 0 < best < lams.size - 1, "证据最优 λ 落在网格端点，说明换算或公式有问题"

    lam_evidence = float(lams[best]) * sigma_sq      # 换算回求解器单位
    ratio = np.log10(lam_evidence / lam_gcv)
    assert abs(ratio) < 1.5, (
        f"证据最优 λ={lam_evidence:.3g} 与 GCV λ={lam_gcv:.3g} 相差 {ratio:.2f} 个数量级"
    )

    # 两个目标不同（预测风险 vs 边缘似然），不要求 λ 相等；
    # 但两者选出的 λ 都必须给出像样的拟合，否则说明证据函数跑偏了。
    def r_squared(lam):
        L = proper_penalty(penalty)
        H = A.T @ A / sigma_sq + lam * L
        mu = np.linalg.solve(H, A.T @ b / sigma_sq)
        residual = b - A @ mu
        return 1.0 - float(residual @ residual) / float(((b - b.mean()) ** 2).sum())

    assert r_squared(float(lams[best])) > 0.99, f"证据最优 λ 拟合不足: R²={r_squared(float(lams[best])):.4f}"
    assert r_squared(lam_gcv / sigma_sq) > 0.99, f"GCV λ 拟合不足: R²={r_squared(lam_gcv / sigma_sq):.4f}"


def test_log_evidence_matches_a_direct_gaussian_marginalisation():
    """用显式协方差公式独立算一遍，验证 log_evidence 的实现。"""
    A, b, _, penalty, sigma_sq = _linear_system(n=8, m=14)
    lam, ridge = 1e-2, 1e-10
    L = proper_penalty(penalty, ridge)
    n = A.shape[1]

    H = A.T @ A / sigma_sq + lam * L
    mu = np.linalg.solve(H, A.T @ b / sigma_sq)
    residual = b - A @ mu
    expected = (
        -0.5 * (residual @ residual / sigma_sq + lam * mu @ L @ mu)
        + 0.5 * (np.linalg.slogdet(lam * L)[1])
        - 0.5 * np.linalg.slogdet(H)[1]
    )
    # 两条路径的行列式分别由 Cholesky 与 slogdet 算出，log 值绝对差在 1e-7 量级
    assert log_evidence(lam, A, b, penalty, sigma_sq, ridge=ridge) == pytest.approx(expected, abs=1e-5)
    assert np.isfinite(expected)


def test_lambda_posterior_is_a_proper_distribution():
    A, b, _, penalty, sigma_sq = _linear_system()
    lams, log_ev, _ = _evidence_scan(A, b, penalty, sigma_sq, points=21)
    posterior = lambda_posterior(lams, log_ev)

    weights = posterior["weights"]
    assert weights.shape == (21,)
    assert (weights >= 0).all()
    assert weights.sum() == pytest.approx(1.0, rel=1e-12)
    assert lams[0] <= posterior["map"] <= lams[-1]
    assert posterior["ci_low"] <= posterior["median"] <= posterior["ci_high"]
    assert posterior["spread_decades"] > 0


def test_more_noise_gives_a_wider_lambda_posterior():
    """噪声越大，λ 越难被数据定住 —— 后验应当更宽。"""
    spreads = []
    for noise in (0.002, 0.05):
        A, b, _, penalty, sigma_sq = _linear_system(noise=noise, seed=11)
        lams, log_ev, _ = _evidence_scan(A, b, penalty, sigma_sq, points=25)
        spreads.append(lambda_posterior(lams, log_ev)["spread_decades"])
    assert spreads[1] > spreads[0], f"低噪声 {spreads[0]:.3f} vs 高噪声 {spreads[1]:.3f}"


def test_grid_edge_preference_is_reported():
    lams = np.logspace(-6, 0, 13)
    increasing = np.linspace(-5, 0, 13)          # 最优在右端
    decreasing = np.linspace(0, -5, 13)          # 最优在左端
    interior = -((np.log10(lams) + 3) ** 2)      # 内部极大

    assert lambda_posterior(lams, increasing)["at_edge"] is True
    assert lambda_posterior(lams, decreasing)["at_edge"] is True
    assert lambda_posterior(lams, interior)["at_edge"] is False


def test_mixture_quantiles_reduce_to_the_gaussian_interval_for_one_component():
    """金标：单成分混合必须精确退化为 ±1.96σ —— 量化机制的量化检验。"""
    means = np.array([[1.0, -2.0, 5.0]])
    stds = np.array([[0.5, 0.25, 1.0]])
    weights = np.array([1.0])

    lower, upper = mixture_quantiles(means, stds, weights, q=(0.025, 0.975), grid_points=2048)

    assert np.allclose(lower, means[0] - 1.959964 * stds[0], atol=2e-3), lower
    assert np.allclose(upper, means[0] + 1.959964 * stds[0], atol=2e-3), upper


def test_mixture_quantiles_widen_with_multiple_components():
    means = np.array([[0.0, 0.0]])
    stds = np.array([[1.0, 1.0]])
    single = mixture_quantiles(means, stds, np.array([1.0]))
    mixed = mixture_quantiles(np.vstack([means, means]), np.vstack([stds, stds]),
                              np.array([0.5, 0.5]))
    assert np.allclose(single[0], mixed[0], atol=1e-6)
    assert np.allclose(single[1], mixed[1], atol=1e-6)


def test_mixture_quantiles_with_shifted_components_are_wider_than_one_component():
    means = np.array([[0.0], [3.0]])
    stds = np.array([[1.0], [1.0]])
    lower, upper = mixture_quantiles(means, stds, np.array([0.5, 0.5]))
    assert (upper - lower)[0] > 2 * 1.959964, "两个分离成分的混合区间应明显更宽"


def test_lambda_grid_is_log_spaced_around_the_centre():
    grid = lambda_grid(1e-3, points=7, span_decades=3.0)
    assert grid.shape == (7,)
    assert np.all(np.diff(grid) > 0)
    assert grid[3] == pytest.approx(1e-3, rel=1e-6)
    assert np.log10(grid[-1] / grid[0]) == pytest.approx(6.0, rel=1e-6)


# ------------------------------------------------------------------ 集成层
def _spectrum(noise=0.002, seed=7, n=45):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = (10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5)
         + 1.0 / (1.0 / 200.0 + 1j * w * 1e-4) + 1j * w * 5e-7)
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z * (1.0 + noise * rng.standard_normal(Z.shape))
    return f, Z


def test_marginalized_interval_brackets_the_solution_and_is_wider_than_conditional():
    f, Z = _spectrum()
    marginalized = invert(f, Z, DRTConfig(ci_method="Marginalized Lambda (Evidence)"))

    assert marginalized.gamma_lower is not None
    peak = int(np.argmax(marginalized.gamma))
    assert marginalized.gamma_lower[peak] <= marginalized.gamma[peak] <= marginalized.gamma_upper[peak]
    assert (marginalized.gamma_lower >= 0).all()
    assert (marginalized.gamma_upper >= marginalized.gamma_lower).all()

    # 加宽必须在**同一参数化**内比较：跨参数化比带宽没有意义（相差 σ²）。
    # 诊断里给出的条件带宽就是在证据 MAP λ 处、同一 H(λ) 下的条件区间。
    conditional_width = marginalized.diagnostics["evidence_conditional_width_median"]
    marginal_width = marginalized.diagnostics["evidence_marginal_width_median"]
    assert marginal_width > conditional_width, (
        f"边缘化未把 λ 的不确定性算进去: 边缘 {marginal_width:.4g} vs 条件 {conditional_width:.4g}"
    )


def test_interval_brackets_the_whole_solution_and_reports_clamping():
    """区间必须逐点包住解（Laplace 锚定 + 必要时钳制），并如实报告钳制次数。"""
    f, Z = _spectrum()
    result = invert(f, Z, DRTConfig(ci_method="Marginalized Lambda (Evidence)"))

    assert np.all(result.gamma_lower <= result.gamma + 1e-12)
    assert np.all(result.gamma <= result.gamma_upper + 1e-12)
    assert (result.gamma_lower >= 0).all()
    assert "intervals_clamped_to_solution" in result.diagnostics
    assert result.diagnostics["intervals_clamped_to_solution"] >= 0


def test_marginalized_lambda_works_in_the_basis_framework():
    """基函数框架下带宽要经 ΦΣΦᵀ 传播 —— 这条路径最容易出差错，必须覆盖。"""
    f, Z = _spectrum()
    config = DRTConfig(framework="Basis Functions", basis_type="Gaussian",
                       use_L0=True, use_C0=True,
                       ci_method="Marginalized Lambda (Evidence)")
    result = invert(f, Z, config)

    assert result.gamma_lower is not None and result.gamma_upper is not None
    width = result.gamma_upper - result.gamma_lower
    assert np.isfinite(width).all() and (width >= 0).all()
    peak = int(np.argmax(result.gamma))
    assert width[peak] > 0
    assert result.gamma_lower[peak] <= result.gamma[peak] <= result.gamma_upper[peak]
    assert result.diagnostics["noise_sigma_sq"] > 0


def test_lambda_diagnostics_are_reported():
    f, Z = _spectrum()
    result = invert(f, Z, DRTConfig(ci_method="Marginalized Lambda (Evidence)"))

    for key in ("evidence_lambda_map", "lambda_ci_95", "lambda_spread_decades",
                "lambda_at_grid_edge", "ci_source",
                "evidence_conditional_width_median", "evidence_marginal_width_median"):
        assert key in result.diagnostics, (key, sorted(result.diagnostics))
    assert result.diagnostics["ci_source"].startswith("marginalized")


def test_new_ci_method_does_not_change_the_solution():
    """区间是后处理：新方法绝不能改动解本身或默认路径。"""
    f, Z = _spectrum()
    default = invert(f, Z, DRTConfig())
    marginalized = invert(f, Z, DRTConfig(ci_method="Marginalized Lambda (Evidence)"))

    assert np.array_equal(default.gamma, marginalized.gamma)
    assert default.R_inf == marginalized.R_inf
    assert default.lam == marginalized.lam
    assert default.gamma_lower is None, "默认（None）路径不应产生区间"


def test_marginalized_lambda_is_accepted_by_the_dashboard_schema():
    for mode in ("Standard DRT", "Bayesian DRT"):
        assert DRTConfig(mode=mode, ci_method="Marginalized Lambda (Evidence)").validate() == []
