# core/evidence.py
"""证据函数与 λ 后验：把"λ 也是估出来的"算进不确定度。

模型（与 `Bayesian Covariance` 同族的无约束线性高斯模型）：

    b = A x + ε,  ε ~ N(0, σ²I),  x ~ N(0, (λL)⁻¹)
    H(λ) = AᵀA/σ² + λL
    μ_λ  = H(λ)⁻¹ Aᵀb/σ²

    log p(b|λ) = −½[ ‖b−Aμ_λ‖²/σ² + λ·μ_λᵀLμ_λ ] + ½log|λL| − ½log|H(λ)|
                 └──── 拟合 + 复杂度惩罚 ────┘   └── Occam 因子 ──┘

对 λ 网格求值后按 `softmax(log p(b|λ))` 得到 λ 的后验权重，再把各 λ 的条件高斯后验
按权重混合，取混合分布的分位数 —— 这就是"边缘化区间"，它比任何单个 λ 处的条件区间更宽，
因为把"λ 没被数据完全定住"这件事算进去了。

## 参数化说明（重要，容易错）

本模块用**标准贝叶斯形式** `H = AᵀA/σ² + λL`。而求解器与 GCV 用的是 `AᵀA + λL`，
两者相差一个 σ²：等价条件是 `λ_这里 = λ_GCV / σ²`。调用方（`core/inversion.py`）负责这个换算，
`diagnostics` 里也会记录，避免两边 λ 混用导致静默错误。

## 两条诚实边界

1. 罚矩阵 `L` 通常**奇异**（零空间是常数/线性方向），严格说先验 improper。这里加一个很小的
   `ridge` 把它变 proper；因此证据对该 ridge 有依赖 —— 这是模型假设，不是实现细节。
2. 证据只在**无约束**高斯模型下有定义；非负约束不进入证据（区间用截断近似），不假装精确。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special

DEFAULT_RIDGE = 1e-10
DEFAULT_GRID_POINTS = 25
DEFAULT_SPAN_DECADES = 3.0
_LAMBDA_FLOOR = 1e-14
_LAMBDA_CEIL = 1e14

# 单成分混合必须精确退化为 ±1.96σ，用标准正态的分位数常量
_QUANTILE_95 = 1.959963984540054


def proper_penalty(penalty, ridge: float = DEFAULT_RIDGE) -> np.ndarray:
    """把奇异罚矩阵变成正定矩阵（证据与后验都要用到这个 proper 先验精度）。"""
    penalty = np.asarray(penalty, dtype=float)
    return penalty + float(ridge) * np.eye(penalty.shape[0])


def lambda_grid(lam_center: float, points: int = DEFAULT_GRID_POINTS,
                span_decades: float = DEFAULT_SPAN_DECADES) -> np.ndarray:
    """以 `lam_center` 为中心、±`span_decades` 个数量级的对数均匀网格。"""
    centre = float(lam_center)
    if not np.isfinite(centre) or centre <= 0:
        centre = 1.0
    low = max(centre * 10.0 ** (-span_decades), _LAMBDA_FLOOR)
    high = min(centre * 10.0 ** span_decades, _LAMBDA_CEIL)
    return np.logspace(np.log10(low), np.log10(high), int(points))


@dataclass
class EvidenceProblem:
    """一次线性高斯问题的证据求值器（Gram 矩阵与罚矩阵行列式只算一次）。"""

    A: np.ndarray
    b: np.ndarray
    L: np.ndarray
    sigma_sq: float
    gram: np.ndarray
    atb: np.ndarray
    logdet_L: float

    @classmethod
    def build(cls, A, b, penalty, sigma_sq, ridge: float = DEFAULT_RIDGE) -> "EvidenceProblem":
        A = np.asarray(A, dtype=float)
        b = np.asarray(b, dtype=float)
        sigma_sq = float(sigma_sq)
        if not np.isfinite(sigma_sq) or sigma_sq <= 0:
            raise ValueError(f"噪声方差必须为正有限值，收到 {sigma_sq!r}")
        L = proper_penalty(penalty, ridge)
        sign, logdet_L = np.linalg.slogdet(L)
        if sign <= 0:
            raise ValueError("罚矩阵加 ridge 后仍非正定，无法构造证据")
        return cls(
            A=A, b=b, L=L, sigma_sq=sigma_sq,
            gram=A.T @ A / sigma_sq, atb=A.T @ b / sigma_sq,
            logdet_L=float(logdet_L),
        )

    @property
    def n_parameters(self) -> int:
        return int(self.A.shape[1])

    def log_evidence(self, lam: float) -> float:
        """log p(b|λ)（丢掉与 λ 无关的常数项，因此只用于 λ 之间的比较）。"""
        lam = float(lam)
        if not np.isfinite(lam) or lam <= 0:
            return -np.inf
        H = self.gram + lam * self.L
        try:
            chol = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            return -np.inf
        mu = np.linalg.solve(H, self.atb)
        residual = self.b - self.A @ mu
        logdet_H = 2.0 * float(np.sum(np.log(np.diag(chol))))
        data_term = float(residual @ residual) / self.sigma_sq
        complexity = lam * float(mu @ (self.L @ mu))
        logdet_prior = self.logdet_L + self.n_parameters * np.log(lam)
        return -0.5 * (data_term + complexity) + 0.5 * logdet_prior - 0.5 * logdet_H

    def curve(self, lams) -> np.ndarray:
        return np.array([self.log_evidence(lam) for lam in np.asarray(lams, dtype=float)])

    def posterior(self, lam: float):
        """该 λ 下的条件高斯后验 (μ_λ, Σ_λ)，Σ 为无约束后验协方差 H⁻¹。"""
        lam = float(lam)
        H = self.gram + lam * self.L
        cov = np.linalg.inv(H)
        cov = (cov + cov.T) / 2.0
        return np.linalg.solve(H, self.atb), cov


def log_evidence(lam, A, b, penalty, sigma_sq, ridge: float = DEFAULT_RIDGE) -> float:
    """单点求值（内部自建求值器；批量请用 `EvidenceProblem` + `curve`）。"""
    return EvidenceProblem.build(A, b, penalty, sigma_sq, ridge=ridge).log_evidence(lam)


def evidence_curve(A, b, penalty, sigma_sq, lams=None, points: int = DEFAULT_GRID_POINTS,
                   span_decades: float = DEFAULT_SPAN_DECADES, lam_center: float = None,
                   ridge: float = DEFAULT_RIDGE):
    """在 λ 网格上求证据；未给 `lams` 时以 `lam_center` 为中心生成网格。"""
    problem = EvidenceProblem.build(A, b, penalty, sigma_sq, ridge=ridge)
    if lams is None:
        if lam_center is None:
            raise ValueError("必须给出 lams 或 lam_center 之一")
        lams = lambda_grid(lam_center, points=points, span_decades=span_decades)
    lams = np.asarray(lams, dtype=float)
    return lams, problem.curve(lams)


def lambda_posterior(lams, log_evidence_values) -> dict:
    """按证据把 λ 网格变成后验分布，并给出摘要统计。"""
    lams = np.asarray(lams, dtype=float)
    values = np.asarray(log_evidence_values, dtype=float)
    if lams.shape != values.shape:
        raise ValueError(f"lams 与证据长度不一致: {lams.shape} vs {values.shape}")

    finite = np.isfinite(values)
    if finite.any():
        shifted = np.where(finite, values - np.max(values[finite]), -np.inf)
        weights = np.exp(shifted)
        weights = weights / weights.sum()
        best_index = int(np.argmax(np.where(finite, values, -np.inf)))
    else:
        weights = np.full(lams.shape, 1.0 / lams.size)
        best_index = int(lams.size // 2)

    log_lams = np.log10(lams)
    mean_log = float(np.sum(weights * log_lams))
    spread = float(np.sqrt(max(np.sum(weights * (log_lams - mean_log) ** 2), 0.0)))
    cdf = np.cumsum(weights)
    return {
        "map": float(lams[best_index]),
        "median": float(np.interp(0.5, cdf, lams)),
        "ci_low": float(np.interp(0.025, cdf, lams)),
        "ci_high": float(np.interp(0.975, cdf, lams)),
        "spread_decades": spread,
        "at_edge": best_index in (0, int(lams.size) - 1),
        "weights": weights,
        "lams": lams,
    }


def mixture_quantiles(means, stds, weights, q=(0.025, 0.975), grid_points: int = 512):
    """高斯混合分布的分位数（逐点计算，向量化）。

    `means`/`stds` 形状 (K, T)：K 个成分在每个点的均值与标准差；`weights` 形状 (K,)。
    返回 (lower, upper)，形状 (T,)。

    这是"边缘化区间"的量化核心：单成分时精确退化为 ±1.96σ（有金标测试）。
    """
    means = np.atleast_2d(np.asarray(means, dtype=float))
    stds = np.atleast_2d(np.asarray(stds, dtype=float))
    weights = np.asarray(weights, dtype=float)
    if means.shape != stds.shape:
        raise ValueError(f"means 与 stds 形状不一致: {means.shape} vs {stds.shape}")
    if means.shape[0] != weights.size:
        raise ValueError(f"权重个数 {weights.size} 与成分数 {means.shape[0]} 不一致")

    scale = np.maximum(np.max(np.abs(means), axis=0, keepdims=True), 1e-12)
    safe_stds = np.maximum(stds, 1e-12 * scale)

    # 每个点用覆盖所有成分的 ±8σ 网格；分位数由混合 CDF 反解
    low = np.min(means - 8.0 * safe_stds, axis=0)
    high = np.max(means + 8.0 * safe_stds, axis=0)
    span = np.maximum(high - low, 1e-12 * scale[0])
    grid = low[None, :] + span[None, :] * np.linspace(0.0, 1.0, int(grid_points))[:, None]

    cdf = np.zeros_like(grid)
    for weight, mean, std in zip(weights, means, safe_stds):
        cdf += weight * special.ndtr((grid - mean[None, :]) / std[None, :])

    lower = np.array([np.interp(q[0], cdf[:, i], grid[:, i]) for i in range(grid.shape[1])])
    upper = np.array([np.interp(q[1], cdf[:, i], grid[:, i]) for i in range(grid.shape[1])])
    return lower, upper
