# core/dct.py
"""电容时间分布（DCT）：在**导纳域**做正则化反演，得到电容随弛豫时间的分布。

## 模型（与资料给出的构造一致）

先测量 EIS 得到 `Z(ω)`，再转到导纳域 `Y(ω) = 1/Z(ω)`，然后假设导纳是
一系列具有不同时间常数 τ 的 Debye 弛豫（串联 RC 支路）的叠加：

    Y(ω) = Y_∞ + jωC_∞ + ∫ γ_DCT(ln τ) · (jωτ)/(1 + jωτ) d ln τ

其中：

* `Y_∞`：并联漏导（S）；`C_∞`：与频率无关的电容（F，阻塞电极的低频极限就靠它）；
* `γ_DCT(ln τ)`：**待求的电容时间分布**（量纲 S = 1/Ω）；
* 电容密度 `c(ln τ) = τ · γ_DCT(ln τ)`（量纲 s·S = **F**），
  总电容 `C_total = ∫ c(ln τ) d ln τ`。

## 为什么必须换到导纳域（本模块与 DRT 的关键区别）

* 阻抗域 DRT 的元件是**并联** RC 支路（`Z = Σ R_k/(1+jωτ_k)`），
  其"电容"不是 `τ·γ`；实测把阻抗域的 γ 乘 τ 会得到偏 3 倍甚至 1e305 的荒谬值。
* DCT 的元件是**串联** RC 支路（`Y_k = jωC_k/(1+jωτ_k)`），因此 `c = τγ` 才成立。
* 对**低频阻抗发散**的体系（阻塞电极、超电容）导纳域数值上更稳，这也是资料强调的一点。

## 数值验证（写实现之前先做的，见 tests/test_dct.py）

| 体系 | 解析预期 | 实测 |
|---|---|---|
| 并联 RC（R=100 Ω, C=1 mF） | 完全由 `C_∞` 承接，无分布内容 | `C_∞ = 1.000000e-3 F`（真 1e-3）、分布 `≈1.8e-15`、`Y_∞ = 1e-2`（真 1e-2） |
| 串联 R_s + C（R_s=100 Ω, C=1 mF） | 单个元件：`Σγ = 1/R_s`、`C_total = C` | `Σγ = 1.00e-2`、`C_total = 1.02e-3 F` |
| 两个串联 RC（5e-4 + 2e-3 F） | `C_total = ΣC_k` | `2.55e-3 F` |

## 诚实边界

* DCT 完全依赖 EIS 数据质量与频段：频段不够宽、低频不够低、体系不满足线性/稳态，
  反演都会出现伪峰或丢真实过程（资料也强调这一点）。本模块给出 `r2` 与 λ 供判断，
  不做"看起来通过了"的假保证。
* `C_total` 是**各串联支路电容之和**；若体系同时存在并联漏导，那部分由 `Y_∞` 承接、
  不计入 `C_total`。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import core.math_engine as eng

DEFAULT_DENSITY = 20          # 每十倍程 τ 网格点数
DEFAULT_TAU_EXT = 10.0
_GCV_LOWER_BOUND = -8.0
MIN_POINTS = 8


@dataclass
class DCTResult:
    """一次 DCT 反演的产出。"""

    freq: np.ndarray
    tau: np.ndarray
    gamma: np.ndarray               # γ_DCT(ln τ)，S
    capacitance_density: np.ndarray  # c(ln τ) = τ·γ，F
    Y_inf: float                    # 并联漏导 S
    C_inf: float                    # 与频率无关的电容 F
    r2: float
    lam: float
    n_points_used: int
    diagnostics: dict = field(default_factory=dict)

    @property
    def C_total(self) -> float:
        """总电容 = ∫ c(ln τ) d ln τ（F）。"""
        if self.tau.size < 2:
            return 0.0
        d_ln = float(np.mean(np.diff(np.log(self.tau))))
        return float(np.sum(self.capacitance_density) * d_ln)

    def cumulative_capacitance(self) -> np.ndarray:
        """从最小 τ 累积到各 τ 的电容（F），用于画累积曲线与看"哪个时间尺度贡献多少"。"""
        if self.tau.size < 2:
            return np.zeros_like(self.tau)
        d_ln = float(np.mean(np.diff(np.log(self.tau))))
        return np.cumsum(self.capacitance_density) * d_ln

    def peak_capacitances(self, window_decades: float = 0.5) -> list:
        """按 DCT 曲线上的局部极大分段，给出每个过程的电容（τ·该段积分）。"""
        from scipy.signal import find_peaks

        if self.tau.size < 3 or not np.any(self.gamma > 0):
            return []
        height = float(np.max(self.gamma))
        index, _ = find_peaks(self.gamma, height=height * 0.02, prominence=height * 0.01,
                              distance=max(1, self.tau.size // 30))
        ln_tau = np.log(self.tau)
        d_ln = float(np.mean(np.diff(ln_tau)))
        window = float(window_decades) * np.log(10.0)
        peaks = []
        for position in index:
            inside = np.abs(ln_tau - ln_tau[position]) <= window
            capacitance = float(np.sum(self.capacitance_density[inside]) * d_ln)
            if capacitance > 0:
                peaks.append({"tau": float(self.tau[position]), "capacitance": capacitance})
        return sorted(peaks, key=lambda item: item["tau"])


def _tau_grid(freq, density: int, tau_ext: float) -> np.ndarray:
    omega = 2.0 * np.pi * np.asarray(freq, dtype=float)
    tau_min = (1.0 / np.max(omega)) / max(tau_ext, 1.0)
    tau_max = (1.0 / np.min(omega)) * max(tau_ext, 1.0)
    decades = max(np.log10(tau_max / tau_min), 1e-6)
    count = max(int(density * decades) + 1, 12)
    return np.logspace(np.log10(tau_min), np.log10(tau_max), count)


def dct_inversion(freq, z_exp, *, density: int = DEFAULT_DENSITY, tau_ext: float = DEFAULT_TAU_EXT,
                  use_gcv: bool = True, lam_manual: float = 1e-4) -> DCTResult:
    """在导纳域做正则化反演，得到电容时间分布 γ_DCT 与电容密度 c = τγ。"""
    freq = np.asarray(freq, dtype=float)
    z_exp = np.asarray(z_exp, dtype=complex)
    if freq.size != z_exp.size:
        raise ValueError(f"频率与阻抗长度不一致：{freq.size} vs {z_exp.size}")
    if freq.size < MIN_POINTS:
        raise ValueError(f"有效频点仅 {freq.size} 个，不足以做 DCT 反演（至少 {MIN_POINTS} 个）。")
    if np.any(np.abs(z_exp) < 1e-300):
        raise ValueError("阻抗里存在 0，无法求导纳 Y = 1/Z。")

    order = np.argsort(freq)[::-1]              # 高频→低频，与阻抗引擎一致
    freq, z_exp = freq[order], z_exp[order]
    omega = 2.0 * np.pi * freq
    admittance = 1.0 / z_exp

    tau = _tau_grid(freq, density, tau_ext)
    ln_tau = np.log(tau)
    d_ln = float(np.mean(np.diff(ln_tau)))

    # 设计矩阵：两列基底（Y_∞、jωC_∞）+ 分布核（**把 dlnτ 乘进列里**，与阻抗引擎同一约定，
    # 于是解出来的系数就是密度 γ，而元件质量 = γ·dlnτ）
    kernel = (1j * omega[:, None] * tau[None, :]) / (1.0 + 1j * omega[:, None] * tau[None, :])
    columns_re = np.column_stack([np.ones_like(omega), np.zeros_like(omega), kernel.real * d_ln])
    columns_im = np.column_stack([np.zeros_like(omega), omega, kernel.imag * d_ln])

    # **不加权**：与写实现前用数值探针验证过的构造完全一致（并联 RC / 串联 RC 的解析
    # 关系都能精确复现）。曾试过按 1/|Y| 做逐行相对加权，结果把条件数搞坏、GCV 选出过大
    # 的 λ、解直接塌到 0（实测 C_total=4.6e-10 而真值 1e-3）—— 在验证过加权版本之前不启用。
    # 局限：|Y| 动态范围很大时（|Z| 跨几个数量级）可能更适合加权，属后续工作。
    A = np.vstack([columns_re, columns_im])
    b = np.concatenate([admittance.real, admittance.imag])

    # 把 A 与 b **同除**一个尺度常数：最小化问题的解不变
    # （argmin ‖A'x−b'‖² + λxᵀPx 与 argmin ‖Ax−b‖²/s² + λxᵀPx 是同一个 x），
    # 但 λ 的量级从此与罚矩阵匹配，GCV 的搜索区间（log10 λ ∈ [lb, 1.5]）才有意义。
    # 不做这一步的实测后果：GCV 在未缩放系统上选出过大的 λ，解直接塌到 0
    # （C_total ≈ 1.3e-12 而真值 1e-3）；缩放后 λ 从 0 到 10 都能给出正确结果。
    data_scale = float(np.max(np.abs(b))) or 1.0
    A = A / data_scale
    b = b / data_scale

    n_base = 2
    penalty = _penalty_matrix(n_base, tau.size)
    if use_gcv:
        lam = float(eng.auto_find_lambda(A, b, penalty, n_base, len(b), _GCV_LOWER_BOUND))
    else:
        lam = float(lam_manual)

    coefficients = eng.solve_nonneg_qp(A, b, penalty, lam, n_base)
    gamma = np.maximum(coefficients[n_base:], 0.0)
    density = tau * gamma

    predicted = (columns_re @ coefficients) + 1j * (columns_im @ coefficients)
    residual = admittance - predicted
    magnitude = np.abs(admittance)
    relative = np.hypot(residual.real, residual.imag) / np.maximum(magnitude, 1e-300)
    ss_res = float(np.sum(np.abs(residual) ** 2))
    ss_tot = float(np.sum(np.abs(admittance - np.mean(admittance)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    return DCTResult(
        freq=freq, tau=tau, gamma=gamma, capacitance_density=density,
        Y_inf=float(coefficients[0]), C_inf=float(coefficients[1]),
        r2=float(r2), lam=lam, n_points_used=int(freq.size),
        diagnostics={
            "dct_rms_relative": float(np.sqrt(np.mean(relative ** 2))),
            "dct_n_tau": int(tau.size),
            "dct_penalty": "2nd-order difference",
            "dct_data_scale": data_scale,   # A 与 b 同除的尺度；lam 是缩放后系统的 λ
        },
    )


def _penalty_matrix(n_base: int, n_tau: int, deriv_order: int = 2) -> np.ndarray:
    """**全尺寸**罚矩阵：基块（Y_∞、C_∞）不罚，只罚分布部分。

    注意必须补零到 (n_base+n_tau) 见方 —— 引擎的 GCV 与求解器都要求罚矩阵与设计矩阵
    同尺寸（实测忘记补零会报 shapes (143,143) vs (141,141) 广播错误）。
    """
    size = int(n_base) + int(n_tau)
    penalty = np.zeros((size, size))
    if n_tau < 3:
        penalty[n_base:, n_base:] = np.eye(n_tau)
        return penalty
    D = np.diff(np.eye(n_tau), n=deriv_order, axis=0)
    block = D.T @ D
    block[0, 0] += 1e-3
    block[-1, -1] += 1e-3
    penalty[n_base:, n_base:] = block
    return penalty


@dataclass
class DCTStability:
    """DCT 的稳定性：把正则强度放大/缩小若干倍，看结论是否还站得住。

    判据（与 DRT 那边的稳健性评估同一思路）：总电容的相对变化 ≤ 15%，
    且峰数变化 ≤ 1 个。两者都满足才算 stable —— 否则"梳状尖峰"很可能只是
    病态反演的伪影，形状不可信（但积分值可能仍可用）。
    """

    c_total_rel_spread: float
    n_peaks_min: int
    n_peaks_max: int
    lam_base: float
    lam_factors: tuple
    stable: bool
    details: list

    def summary_text(self) -> str:
        mark = "stable" if self.stable else "UNSTABLE"
        # 图里用 ASCII：matplotlib 默认字体没有中文/特殊符号，且标题过长会被裁
        return (f"Stability: {mark} (C_total spread +/-{100.0 * self.c_total_rel_spread:.1f}%, "
                f"peaks {self.n_peaks_min}..{self.n_peaks_max})")


def assess_dct_stability(freq, z_exp, factors=(0.3, 3.0), *, density: int = DEFAULT_DENSITY,
                         tau_ext: float = DEFAULT_TAU_EXT,
                         c_total_tolerance: float = 0.15) -> DCTStability:
    """在 λ×factors 上重算 DCT，判断积分值与峰数是否稳定。"""
    base = dct_inversion(freq, z_exp, density=density, tau_ext=tau_ext)
    totals = [base.C_total]
    peaks = [len(base.peak_capacitances())]
    details = [{"factor": 1.0, "C_total": base.C_total, "n_peaks": peaks[0], "lam": base.lam}]
    for factor in factors:
        variant = dct_inversion(freq, z_exp, density=density, tau_ext=tau_ext,
                                use_gcv=False, lam_manual=base.lam / float(factor))
        totals.append(variant.C_total)
        peaks.append(len(variant.peak_capacitances()))
        details.append({"factor": 1.0 / float(factor), "C_total": variant.C_total,
                        "n_peaks": peaks[-1], "lam": variant.lam})

    typical = max(abs(value) for value in totals) or 1.0
    spread = (max(totals) - min(totals)) / typical
    stable = spread <= c_total_tolerance and (max(peaks) - min(peaks)) <= 1
    return DCTStability(
        c_total_rel_spread=float(spread), n_peaks_min=int(min(peaks)),
        n_peaks_max=int(max(peaks)), lam_base=float(base.lam),
        lam_factors=tuple(float(f) for f in factors), stable=bool(stable),
        details=details,
    )
