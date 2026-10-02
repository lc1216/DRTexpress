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

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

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

    return KKResult(
        freq=freq, z_kk=z_kk,
        residual_re=residual_re, residual_im=residual_im,
        relative_re=relative_re, relative_im=relative_im,
        rms_residual=rms_residual, max_residual=max_residual,
        tolerance=float(tolerance), is_compliant=bool(rms_residual <= tolerance),
        n_elements=len(tau_grid), R_0=float(coefficients[0]),
        L=inductance,
        n_points=int(freq.size),
    )


def _tau_grid(freq, points_per_decade, tau_ext):
    """覆盖（并适度外扩）实测频段的 log 均匀 τ 网格。"""
    omega = 2.0 * np.pi * np.asarray(freq, dtype=float)
    tau_min = (1.0 / np.max(omega)) / max(tau_ext, 1.0)
    tau_max = (1.0 / np.min(omega)) * max(tau_ext, 1.0)
    decades = max(np.log10(tau_max / tau_min), 1e-6)
    count = max(int(points_per_decade * decades) + 1, 5)
    return np.logspace(np.log10(tau_min), np.log10(tau_max), count)
