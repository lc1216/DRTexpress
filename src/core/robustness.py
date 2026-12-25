# core/robustness.py
"""峰稳健性评估：回答"这个峰是真的吗"。

单次反演给出的峰，可能只是某个 λ 与某个频段下的产物。做法是把 (λ × 频段) 扰动一圈、
重跑反演，再看每个峰是否**一直存在、位置不漂、面积稳定**：

* 存活率    —— 有多少次运行里该峰仍然显著（局部 γ 达到参考峰高的 `survival_threshold`）
* 峰位漂移  —— 该峰位置（ln τ）在各次运行中的离散度（十年为单位）
* 面积范围  —— 在峰位窗口内积分得到的面积，给出一段区间

三条判据任一不满足即判为**非稳健**，并在 `reasons` 里写明是哪一条。

诚实边界：

1. 判据是工程近似，阈值（存活率、漂移容差、窗口宽度）都可配；它们表达的是
   "这个峰对分析选择有多敏感"，而不是统计显著性检验。
2. 各次运行的 τ 网格可能不同（改频段就会变），因此一律**插值对齐**到参考网格后再比较。
3. 频段扰动靠收紧 `f_min/f_max` 实现，会丢弃部分频点；本模块如实记录被丢弃的点数。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from core.config import DRTConfig
from core.inversion import invert

DEFAULT_LAMBDA_FACTORS = (0.1, 1.0, 10.0)
DEFAULT_BAND_FACTORS = (1.0, 1.3, 1.6)
DEFAULT_SURVIVAL_THRESHOLD = 0.6
DEFAULT_SHIFT_TOLERANCE_DECADES = 0.30
DEFAULT_WINDOW_DECADES = 0.5
_PEAK_HEIGHT_FRACTION = 0.02
_PEAK_PROMINENCE_FRACTION = 0.01


@dataclass
class PeakStability:
    """一个峰在扰动下的表现。"""

    tau: float
    survival: float
    gamma_median: float
    gamma_iqr: tuple
    area_median: float
    area_range: tuple
    tau_spread_decades: float
    robust: bool
    reasons: list = field(default_factory=list)

    @property
    def area_ratio(self) -> float:
        low, high = self.area_range
        return float(high / low) if low > 0 else float("inf")


@dataclass
class StabilityReport:
    runs: int
    runs_used: int
    runs_failed: int
    lambda_factors: tuple
    band_factors: tuple
    peaks: list
    dropped_points: int = 0
    survival_threshold: float = DEFAULT_SURVIVAL_THRESHOLD
    shift_tolerance_decades: float = DEFAULT_SHIFT_TOLERANCE_DECADES
    cancelled: bool = False
    # 失败运行的明细：[(λ 因子, 频段因子, 失败原因), ...]，便于定位"为什么少了 N 次"
    failed_details: list = field(default_factory=list)

    def robust_peaks(self) -> list:
        return [peak for peak in self.peaks if peak.robust]

    def fragile_peaks(self) -> list:
        return [peak for peak in self.peaks if not peak.robust]

    def summary(self) -> str:
        lines = [
            f"峰稳健性评估：{self.runs_used}/{self.runs} 次运行可用"
            f"（λ 因子 {self.lambda_factors} × 频段因子 {self.band_factors}）",
        ]
        if self.cancelled:
            lines.append("⚠️ 评估被取消：下面是**部分结果**，存活率等统计基于已完成的运行")
        robust = self.robust_peaks()
        fragile = self.fragile_peaks()
        lines.append(f"稳健峰 {len(robust)} 个: " + (
            ", ".join(f"τ={peak.tau:.2e}（面积 {peak.area_median:.3g}，存活 {peak.survival:.0%}）"
                      for peak in robust) or "无"
        ))
        lines.append(f"非稳健峰 {len(fragile)} 个: " + (
            ", ".join(f"τ={peak.tau:.2e}（面积 {peak.area_median:.3g}，存活 {peak.survival:.0%}；"
                      + "；".join(peak.reasons) + "）" for peak in fragile) or "无"
        ))
        if self.runs_failed:
            lines.append(f"其中 {self.runs_failed} 次运行失败/数值无效，已从统计中剔除")
        if self.failed_details:
            first = self.failed_details[0]
            lines.append(f"  首次失败原因（λ×{first[0]}, 频段×{first[1]}）: {first[2]}")
        return "\n".join(lines)


# --------------------------------------------------------------- 判据（纯函数）
def _detect_peaks(ln_tau, gamma):
    max_gamma = float(np.max(gamma)) if gamma.size else 1.0
    distance = max(1, len(gamma) // 30)
    index, _ = find_peaks(
        gamma,
        height=max_gamma * _PEAK_HEIGHT_FRACTION,
        prominence=max_gamma * _PEAK_PROMINENCE_FRACTION,
        distance=distance,
    )
    return index


def _interpolate_runs(reference_ln_tau, runs):
    """把各次运行的 γ 插值到参考 ln τ 网格上；返回 (有效运行列表, 失败次数)。"""
    used, failed = [], 0
    for tau_k, gamma_k in runs:
        tau_k = np.asarray(tau_k, dtype=float)
        gamma_k = np.asarray(gamma_k, dtype=float)
        if tau_k.size < 2 or gamma_k.size != tau_k.size or not np.all(np.isfinite(gamma_k)):
            failed += 1
            continue
        order = np.argsort(tau_k)
        values = np.interp(reference_ln_tau, np.log(tau_k[order]), gamma_k[order],
                           left=0.0, right=0.0)
        if not np.all(np.isfinite(values)):
            failed += 1
            continue
        used.append(values)
    return used, failed


def assess_stability_from_runs(reference_tau, reference_gamma, runs, *,
                               survival_threshold: float = DEFAULT_SURVIVAL_THRESHOLD,
                               shift_tolerance_decades: float = DEFAULT_SHIFT_TOLERANCE_DECADES,
                               window_decades: float = DEFAULT_WINDOW_DECADES) -> StabilityReport:
    """给定参考 γ 与各次运行的 (τ, γ)，评估每个峰的稳健性。"""
    reference_tau = np.asarray(reference_tau, dtype=float)
    reference_gamma = np.asarray(reference_gamma, dtype=float)
    reference_ln_tau = np.log(reference_tau)
    d_ln = float(np.mean(np.diff(reference_ln_tau))) if reference_tau.size > 1 else 0.05
    # 窗口与漂移容差都以"十年"为单位，而参考网格是 ln τ —— 必须换算，
    # 否则漂移超过窗口的峰会被钉在窗口边缘、漂移量被低估（实测踩过）。
    window_ln = float(window_decades) * np.log(10.0)

    run_values, failed = _interpolate_runs(reference_ln_tau, list(runs))
    if not run_values:
        raise ValueError("没有任何可用的运行结果，无法评估稳健性")
    run_matrix = np.asarray(run_values, dtype=float)          # (K, T)

    peaks = []
    for index in _detect_peaks(reference_ln_tau, reference_gamma):
        centre = reference_ln_tau[index]
        height = float(reference_gamma[index])

        # 存活率：该位置在各次运行中是否仍达到参考峰高的阈值比例
        ratios = run_matrix[:, index] / height if height > 0 else np.zeros(len(run_values))
        survival = float(np.mean(ratios >= survival_threshold))

        # 峰位漂移：在窗口内找局部最大，统计位置离散度（换算成十年）
        inside = np.abs(reference_ln_tau - centre) <= window_ln
        positions = []
        for values in run_matrix:
            window_values = np.where(inside, values, -np.inf)
            positions.append(reference_ln_tau[int(np.argmax(window_values))])
        tau_spread_decades = float(np.std(positions) / np.log(10.0))

        # 面积：在窗口内积分（梯形，等间距）
        window_slice = np.abs(reference_ln_tau - centre) <= window_ln
        areas = np.array([float(np.sum(values[window_slice]) * d_ln) for values in run_matrix])

        gamma_at_peak = run_matrix[:, index]
        reasons = []
        if survival < survival_threshold:
            reasons.append(f"存活率 {survival:.0%} 低于阈值 {survival_threshold:.0%}")
        if tau_spread_decades > shift_tolerance_decades:
            reasons.append(f"峰位漂移 {tau_spread_decades:.2f} 十年 超过容差 {shift_tolerance_decades:.2f}")

        peaks.append(PeakStability(
            tau=float(reference_tau[index]),
            survival=survival,
            gamma_median=float(np.median(gamma_at_peak)),
            gamma_iqr=(float(np.percentile(gamma_at_peak, 25)),
                       float(np.percentile(gamma_at_peak, 75))),
            area_median=float(np.median(areas)),
            area_range=(float(np.min(areas)), float(np.max(areas))),
            tau_spread_decades=tau_spread_decades,
            robust=not reasons,
            reasons=reasons,
        ))

    lam_factors = getattr(runs, "lambda_factors", ())
    return StabilityReport(
        runs=len(run_values) + failed,
        runs_used=len(run_values),
        runs_failed=failed,
        lambda_factors=tuple(lam_factors),
        band_factors=tuple(getattr(runs, "band_factors", ())),
        peaks=peaks,
        survival_threshold=survival_threshold,
        shift_tolerance_decades=shift_tolerance_decades,
    )


# --------------------------------------------------------------- 评估（跑反演）
def _perturbed_config(config: DRTConfig, lam_reference: float, lam_factor: float,
                      band_factor: float, f_min: float, f_max: float) -> DRTConfig:
    perturbed = copy.deepcopy(config)
    perturbed.use_gcv = False
    perturbed.lam_manual = float(lam_reference * lam_factor)
    if band_factor != 1.0:
        perturbed.f_min = float(f_min * band_factor)
        perturbed.f_max = float(f_max / band_factor)
    return perturbed


def assess_peak_stability(freq, z_exp, config: DRTConfig = None, *,
                          lambda_factors=DEFAULT_LAMBDA_FACTORS,
                          band_factors=DEFAULT_BAND_FACTORS,
                          survival_threshold: float = DEFAULT_SURVIVAL_THRESHOLD,
                          shift_tolerance_decades: float = DEFAULT_SHIFT_TOLERANCE_DECADES,
                          window_decades: float = DEFAULT_WINDOW_DECADES,
                          should_stop=None) -> StabilityReport:
    """在 (λ 因子 × 频段因子) 网格上重跑反演，评估每个峰的稳健性。

    参考解是**用户配置下的默认反演**（界面里看到的曲线），各次扰动解用来判断哪些峰经得起扰动。

    `should_stop`（`threading.Event` 或回调）请求**协作式取消**：在两次运行之间检查，
    已取消时返回**部分结果**并把 `report.cancelled` 置为 True（正在算的那次无法中途打断）。
    """
    config = config or DRTConfig()
    freq = np.asarray(freq, dtype=float)
    z_exp = np.asarray(z_exp, dtype=complex)

    reference = invert(freq, z_exp, config)
    lam_reference = float(reference.lam)
    # 频段扰动的基准是**参考反演实际使用的有效频段**，而不是数据全频段：
    # 用户若把 f_min/f_max 收紧过，以数据极值为基准再乘 band_factor 反而可能
    # 把被参考解排除掉的频点重新纳入，参考解与扰动解就不在同一语义下了。
    data_low, data_high = float(np.min(freq)), float(np.max(freq))
    configured_low = float(getattr(config, "f_min", 0.0) or 0.0)
    configured_high = float(getattr(config, "f_max", 0.0) or np.inf)
    f_min = max(data_low, configured_low)
    f_max = min(data_high, configured_high)
    if not (f_max > f_min > 0):
        f_min, f_max = data_low, data_high

    runs, dropped, stopped = [], 0, False
    failed_details = []
    for lam_factor in lambda_factors:
        for band_factor in band_factors:
            if should_stop is not None and (
                should_stop.is_set() if hasattr(should_stop, "is_set") else should_stop()
            ):
                stopped = True
                break
            perturbed = _perturbed_config(config, lam_reference, lam_factor, band_factor, f_min, f_max)
            try:
                result = invert(freq, z_exp, perturbed)
            except Exception as exc:
                # 不再只塞一条 NaN 哑运行：把原因记下来（点数不足 / 数值失败…）
                failed_details.append((float(lam_factor), float(band_factor),
                                       f"{type(exc).__name__}: {exc}"))
                runs.append((np.array([1.0, 2.0]), np.array([np.nan, np.nan])))
                continue
            runs.append((result.tau, result.gamma))
            dropped += int(result.n_points_dropped)
        if stopped:
            break

    if stopped and not runs:
        # 一上来就被取消：没有可用的扰动解，直接返回空报告（不抛异常）
        return StabilityReport(
            runs=len(lambda_factors) * len(band_factors), runs_used=0, runs_failed=0,
            lambda_factors=tuple(float(v) for v in lambda_factors),
            band_factors=tuple(float(v) for v in band_factors),
            peaks=[], dropped_points=0, cancelled=True,
        )

    report = assess_stability_from_runs(
        reference.tau, reference.gamma, runs,
        survival_threshold=survival_threshold,
        shift_tolerance_decades=shift_tolerance_decades,
        window_decades=window_decades,
    )
    report.lambda_factors = tuple(float(value) for value in lambda_factors)
    report.band_factors = tuple(float(value) for value in band_factors)
    report.runs = len(lambda_factors) * len(band_factors)
    report.dropped_points = dropped
    report.cancelled = bool(stopped)
    report.failed_details = failed_details
    return report
