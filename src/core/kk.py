# core/kk.py
"""Kramers-Kronig 依从性检验（Lin-KK，Schönleber et al. 2014）。

调用方必须知道的事实：

* `lin_kk(freq, z_exp, ...)` 是纯函数，只需要**实测谱**，不需要任何 DRT 拟合结果。
* 判据模型是 Voigt 网络 `R_0 + Σ R_k/(1+jωτ_k) (+ jωL)`，按构造即 K-K 合规；
  因此残差反映的是"数据本身是否因果/线性/稳态"，而不是某个 DRT 模型的失配。
* 拟合用**按 |Z| 加权**的非负最小二乘（相对残差最小化），系数天然非负。
* 残差符号约定：`experiment − model`；`relative_*` 是相对 |Z| 的百分比。
* `is_compliant` 的判据是相对残差 RMS ≤ `tolerance`（默认 1%，与用户文档一致）。
* 频段（f_min/f_max）是硬约束：点数不足会抛 ValueError，不静默改用全频段。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

DEFAULT_TOLERANCE = 1.0  # 相对残差 RMS 的百分比阈值


@dataclass
class KKResult:
    """一次 Lin-KK 检验的产出。"""

    freq: np.ndarray
    z_kk: np.ndarray
    residual_re: np.ndarray
    residual_im: np.ndarray
    relative_re: np.ndarray
    relative_im: np.ndarray
    rms_residual: float
    max_residual: float
    tolerance: float
    is_compliant: bool
    n_elements: int
    R_0: float
    L: float
    n_points: int
    trend: dict = field(default_factory=dict)
    recommendation: str = ""

    @property
    def verdict(self) -> str:
        state = "PASS" if self.is_compliant else "FAIL"
        return (
            f"{state}: 相对残差 RMS = {self.rms_residual:.3f}% "
            f"(阈值 {self.tolerance:.2f}%)，最大 {self.max_residual:.3f}%"
        )


def lin_kk(freq, z_exp, *, points_per_decade=10, tau_ext=10.0, use_inductance=True,
           tolerance=DEFAULT_TOLERANCE, f_min=None, f_max=None) -> KKResult:
    """对实测阻抗谱做 Lin-KK 检验。"""
    freq = np.asarray(freq, dtype=float)
    z_exp = np.asarray(z_exp, dtype=complex)
    if freq.size != z_exp.size:
        raise ValueError(f"频率与阻抗长度不一致：{freq.size} vs {z_exp.size}")
    if freq.size < 5:
        raise ValueError(f"有效频点仅 {freq.size} 个，不足以做 K-K 检验。")

    if f_min is not None or f_max is not None:
        lower = -np.inf if f_min is None else float(f_min)
        upper = np.inf if f_max is None else float(f_max)
        mask = (freq >= lower) & (freq <= upper)
        if int(np.sum(mask)) < 5:
            raise ValueError(
                f"频段 [{lower:g}, {upper:g}] Hz 内仅剩 {int(np.sum(mask))} 个频点，"
                f"不足以做 K-K 检验（原始 {freq.size} 点）。"
            )
        freq, z_exp = freq[mask], z_exp[mask]

    order = np.argsort(freq)[::-1]  # 统一为高频→低频
    freq, z_exp = freq[order], z_exp[order]

    omega = 2.0 * np.pi * freq
    tau_grid = _tau_grid(freq, points_per_decade, tau_ext)

    # 设计矩阵：R_0 + Σ R_k/(1+jωτ_k) [+ jωL]，按 |Z| 加权以最小化相对残差
    weight = 1.0 / np.maximum(np.abs(z_exp), np.max(np.abs(z_exp)) * 1e-6)
    real_columns = [np.ones_like(omega)]
    imag_columns = [np.zeros_like(omega)]
    for tau in tau_grid:
        wt = omega * tau
        real_columns.append(1.0 / (1.0 + wt ** 2))
        imag_columns.append(-wt / (1.0 + wt ** 2))
    if use_inductance:
        scale = 1.0 / np.max(omega)
        real_columns.append(np.zeros_like(omega))
        imag_columns.append(omega * scale)

    design = np.vstack([
        np.column_stack(real_columns) * weight[:, None],
        np.column_stack(imag_columns) * weight[:, None],
    ])
    data = np.concatenate([z_exp.real * weight, z_exp.imag * weight])

    coefficients, _ = nnls(design, data)
    coefficients = np.maximum(coefficients, 0.0)

    model_real = np.column_stack(real_columns) @ coefficients
    model_imag = np.column_stack(imag_columns) @ coefficients
    z_kk = model_real + 1j * model_imag

    # 电感列的形状是 ω·(1/ω_max)，故系数 c 对应的物理电感为 L = c / ω_max
    inductance = float(coefficients[-1] / np.max(omega)) if use_inductance else 0.0

    residual_re = z_exp.real - z_kk.real
    residual_im = z_exp.imag - z_kk.imag
    magnitude = np.abs(z_exp)
    relative_re = residual_re / magnitude * 100.0
    relative_im = residual_im / magnitude * 100.0

    # 复残差模的相对值（同时含实虚部），RMS 与最大值都用它
    relative_magnitude = np.hypot(residual_re, residual_im) / magnitude * 100.0
    rms_residual = float(np.sqrt(np.mean(relative_magnitude ** 2)))
    max_residual = float(np.max(relative_magnitude))

    result = KKResult(
        freq=freq, z_kk=z_kk,
        residual_re=residual_re, residual_im=residual_im,
        relative_re=relative_re, relative_im=relative_im,
        rms_residual=rms_residual, max_residual=max_residual,
        tolerance=float(tolerance), is_compliant=bool(rms_residual <= tolerance),
        n_elements=len(tau_grid), R_0=float(coefficients[0]),
        L=inductance,
        n_points=int(freq.size),
    )
    result.trend = residual_trend(freq, relative_magnitude)
    result.recommendation = _recommendation(result)
    return result


# ------------------------------------------------- 趋势检验与处置建议
def residual_trend(freq, residual_percent, *, rho_threshold: float = 0.4,
                   p_threshold: float = 0.05) -> dict:
    """残差是否随频率有**系统性趋势**（而不是随机散布）。

    用 Spearman 秩相关（对非线性单调关系也敏感，且不受量纲影响）。
    `|ρ| > rho_threshold` 且 `p < p_threshold` 时判为系统性趋势 —— 这通常意味着
    数据本身有问题（漂移、非稳态、非因果），而不是随机噪声，去点也救不回来。

    阈值取 `|ρ| ≥ 0.4`（而不是 0.5）是刻意的：这里"漏报一个真实问题"的代价
    （用户拿有问题的数据去反演、还以为只是噪声）比"多提醒一次"更大；
    同时保留 p 值条件，避免大数据量下把微不足道的趋势也报出来。
    """
    freq = np.asarray(freq, dtype=float)
    residual = np.asarray(residual_percent, dtype=float)
    if freq.size != residual.size:
        raise ValueError(f"频率与残差长度不一致：{freq.size} vs {residual.size}")
    if freq.size < 5:
        raise ValueError(f"残差趋势检验至少需要 5 个点，收到 {freq.size} 个。")

    finite = np.isfinite(freq) & np.isfinite(residual)
    if int(np.sum(finite)) < 5 or np.allclose(residual[finite], residual[finite][0]):
        return {"rho": 0.0, "p_value": 1.0, "is_systematic": False, "note": "残差无变化或点太少"}

    rho, p_value = spearmanr(freq[finite], np.abs(residual[finite]))
    rho = float(0.0 if np.isnan(rho) else rho)
    p_value = float(1.0 if np.isnan(p_value) else p_value)
    systematic = abs(rho) > rho_threshold and p_value < p_threshold
    note = (
        f"残差随频率有系统性趋势（Spearman ρ={rho:+.2f}, p={p_value:.3g}）——"
        "通常说明数据存在漂移/非稳态/非因果，去点难以解决"
        if systematic else
        f"残差无系统性趋势（ρ={rho:+.2f}, p={p_value:.3g}），表现为随机散布"
    )
    return {"rho": rho, "p_value": p_value, "is_systematic": bool(systematic), "note": note}


def _recommendation(result: "KKResult") -> str:
    """给用户一句可执行的结论：过 / 不过 + 最差点在哪 + 是否有系统性趋势。"""
    freq = np.asarray(result.freq, dtype=float)
    worst = int(np.argmax(np.hypot(result.residual_re, result.residual_im)
                          / np.abs(result.z_kk) * 100.0))
    head = "PASS" if result.is_compliant else "FAIL"
    text = (f"{head}: 相对残差 RMS {result.rms_residual:.3f}%（阈值 {result.tolerance:.2f}%），"
            f"最差点 f={freq[worst]:.4g} Hz")
    trend = getattr(result, "trend", None)
    if trend:
        text += "；" + trend["note"]
    if not result.is_compliant and not (trend or {}).get("is_systematic"):
        text += "；建议用 suggest_point_drops() 找出可去掉的坏点"
    return text


def suggest_point_drops(freq, z_exp, *, k_max: int = 5, **lin_kk_kwargs) -> dict:
    """逐步去掉残差最大的点，找出让 Lin-KK 通过的最小点集。

    贪心策略：每次去掉当前残差最大的一个频点后重新检验，最多试 `k_max` 轮。
    因此最多调用 `k_max + 1` 次 Lin-KK（成本有上限，不会爆炸）。

    返回 dict：`passed / n_dropped / dropped_freqs / rms_before / rms_after / kk_calls / reason`。
    """
    freq = np.asarray(freq, dtype=float)
    z_exp = np.asarray(z_exp, dtype=complex)
    if freq.size != z_exp.size:
        raise ValueError(f"频率与阻抗长度不一致：{freq.size} vs {z_exp.size}")

    baseline = lin_kk(freq, z_exp, **lin_kk_kwargs)
    calls = 1
    if baseline.is_compliant:
        return {
            "passed": True, "n_dropped": 0, "dropped_freqs": [],
            "rms_before": baseline.rms_residual, "rms_after": baseline.rms_residual,
            "kk_calls": calls, "reason": "数据已通过 Lin-KK 检验，无需去点",
        }

    keep = np.ones(freq.size, dtype=bool)
    dropped = []
    last = baseline
    for _ in range(max(int(k_max), 0)):
        magnitude = np.hypot(last.residual_re, last.residual_im) / np.abs(last.z_kk) * 100.0
        worst_local = int(np.argmax(magnitude))
        worst_freq = float(np.asarray(last.freq, dtype=float)[worst_local])
        global_index = int(np.argmin(np.abs(freq - worst_freq)))
        keep[global_index] = False
        dropped.append(worst_freq)

        if int(np.sum(keep)) < 5:
            break
        last = lin_kk(freq[keep], z_exp[keep], **lin_kk_kwargs)
        calls += 1
        if last.is_compliant:
            return {
                "passed": True, "n_dropped": len(dropped), "dropped_freqs": dropped,
                "rms_before": baseline.rms_residual, "rms_after": last.rms_residual,
                "kk_calls": calls,
                "reason": f"去掉 {len(dropped)} 个频点后通过（RMS {baseline.rms_residual:.3f}% → "
                          f"{last.rms_residual:.3f}%）",
            }

    return {
        "passed": False, "n_dropped": len(dropped), "dropped_freqs": dropped,
        "rms_before": baseline.rms_residual, "rms_after": last.rms_residual,
        "kk_calls": calls,
        "reason": f"去掉最多的 {len(dropped)} 个点仍未通过（RMS {last.rms_residual:.3f}%）；"
                  "系统性偏差靠去点解决不了，请检查数据本身（漂移/非稳态/接线）",
    }


def _tau_grid(freq, points_per_decade, tau_ext):
    """覆盖（并适度外扩）实测频段的 log 均匀 τ 网格。"""
    omega = 2.0 * np.pi * np.asarray(freq, dtype=float)
    tau_min = (1.0 / np.max(omega)) / max(tau_ext, 1.0)
    tau_max = (1.0 / np.min(omega)) * max(tau_ext, 1.0)
    decades = max(np.log10(tau_max / tau_min), 1e-6)
    count = max(int(points_per_decade * decades) + 1, 5)
    return np.logspace(np.log10(tau_min), np.log10(tau_max), count)
