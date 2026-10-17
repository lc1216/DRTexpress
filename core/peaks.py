# core/peaks.py
"""分峰模型与峰数选择。

设计要点：**默认仍是经验伪 Voigt**，物理核（ZARC / Cole-Cole）是**可选**项，
两者共用同一套拟合、面积、误差与峰数选择逻辑，调用方只换一个模型名。

    PEAK_MODELS = ("Pseudo-Voigt", "ZARC (Cole-Cole)", "Cole-Davidson (CD)")

ZARC 峰形（已用 DRT 积分反算阻抗验证，相对偏差 ~1e-12，且 ∫γ dlnτ = R）：

    Z(ω) = R / (1 + (jωτ₀)^α)
    γ(ln τ) = (R / 2π) · sin(απ) / ( cosh(α·(ln τ − ln τ₀)) + cos(απ) )

注意 α 上限钳到 0.999：α = 1 时 ZARC 退化为 Debye（δ 峰），公式在该点为 0/0。

Cole-Davidson 峰形（**不对称**，物理合法：仍是 Debye 分布的非负叠加）：

    Z(ω) = R / (1 + jωτ₀)^β
    γ(ln τ) = (R/π) · sin(βπ) · (τ/(τ₀−τ))^β        (τ < τ₀，τ ≥ τ₀ 处为 0)

它的 γ 在 τ → τ₀ 处有 **1/(τ₀−τ)^β 的可积发散**（∫γ dlnτ 仍严格等于 R，
因为 CDF = I_{τ/τ₀}(β, 1−β) 是正则化不完全 Beta 函数）。
因此本模块**不直接用该密度**，而用**格子平均**：

    ⟨γ⟩_i = R · [ I_{u_{i+1}}(β,1−β) − I_{u_{i−1}}(β,1−β) ] / Δln τ

这样既没有发散（曲线是有限的、类似被平滑后的实测峰形），面积又**精确等于 R**，
与"离散 DRT 本身就是格子平均密度"的含义一致。

实测可恢复性（合成 Z(ω)=R/(1+jωτ₀)^β → 本仓库反演 → 用 CD 拟合，τ₀=0.1 s）：
β 真值 0.50/0.70/0.90 → 拟合 0.542/0.677/0.913（偏差 1~8%）；τ₀ 拟合 0.1054（系统偏高约 5%）；
峰面积 0.997/0.9998/1.0000 —— **面积（=电阻）可靠，β/τ₀ 有可量化的系统偏差**。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

PEAK_MODELS = ("Pseudo-Voigt", "ZARC (Cole-Cole)", "Cole-Davidson (CD)")
DEFAULT_PEAK_MODEL = "Pseudo-Voigt"

ALPHA_MAX = 0.999
BETA_BOUNDS = (0.40, 0.95)   # 下限 0.4：更小的 β 分布会伸出网格（面积被截断，不可辨识）；
                             # 上限 0.95：接近 Debye（δ 峰）
SIGMA_BOUNDS = (0.05, 3.0)
_TAU_WINDOW = 1.2  # 峰位在初值附近允许的搜索范围（ln τ 单位）


# --------------------------------------------------------------- 峰形函数
def pseudo_voigt_func(x, amp, mu, sigma, eta=0.25):
    """伪 Voigt 峰形：高斯核（弥散）与洛伦兹核（弛豫）的线性凸组合。"""
    sigma = max(sigma, 1e-4)
    gauss = np.exp(-((x - mu) ** 2) / (2.0 * sigma ** 2))
    lorentz = 1.0 / (1.0 + ((x - mu) / sigma) ** 2)
    return amp * ((1.0 - eta) * gauss + eta * lorentz)


def multi_pseudo_voigt(x, *params):
    """多峰伪 Voigt 叠加模型：每峰 4 个自由度 [amp, mu, sigma, eta]。"""
    y = np.zeros_like(x)
    for i in range(0, len(params), 4):
        amp, mu, sigma, eta = params[i:i + 4]
        y += pseudo_voigt_func(x, amp, mu, sigma, eta)
    return y


def zarc_peak(ln_tau, resistance, ln_tau0, alpha):
    """ZARC（Cole-Cole）元素在 DRT 空间的解析峰形。"""
    alpha = float(np.clip(alpha, 1e-4, ALPHA_MAX))
    u = np.asarray(ln_tau, dtype=float) - ln_tau0
    denominator = np.cosh(alpha * u) + np.cos(alpha * np.pi)
    denominator = np.maximum(denominator, 1e-300)
    return (resistance / (2.0 * np.pi)) * np.sin(alpha * np.pi) / denominator


def cole_davidson_peak(ln_tau, resistance, ln_tau0, beta):
    """Cole-Davidson 在 DRT 空间的**格子平均**峰形（有限值，面积精确等于 R）。

    直接用密度 (R/π)sin(βπ)(τ/(τ₀−τ))^β 会在 τ=τ₀ 发散（可积），
    朴素采样求和会给出天文数字（实测面积能到 1e6 量级）；
    因此用 CDF 的差分算每格的平均密度：CDF(u) = I_u(β, 1−β)（正则化不完全 Beta）。
    """
    from scipy.special import betainc

    ln_tau = np.asarray(ln_tau, dtype=float)
    if ln_tau.size < 2:
        raise ValueError("Cole-Davidson 峰形至少需要 2 个网格点")
    beta = float(np.clip(beta, *BETA_BOUNDS))
    d_ln = float(np.mean(np.diff(ln_tau)))
    # 以给定点为格子中心，向外各推出半格，得到 size+1 个格子边界
    edges = np.empty(ln_tau.size + 1)
    edges[:-1] = ln_tau - 0.5 * d_ln
    edges[-1] = ln_tau[-1] + 0.5 * d_ln
    u_edges = np.exp(edges - float(ln_tau0))
    u_edges = np.clip(u_edges, 0.0, 1.0)
    cdf = np.where(u_edges >= 1.0, 1.0, betainc(beta, 1.0 - beta, u_edges))
    return float(resistance) * np.diff(cdf) / d_ln


def multi_cole_davidson(ln_tau, *params):
    """多峰 Cole-Davidson 叠加模型：每峰 3 个自由度 [R, ln τ₀, β]。"""
    y = np.zeros_like(ln_tau)
    for i in range(0, len(params), 3):
        resistance, ln_tau0, beta = params[i:i + 3]
        y += cole_davidson_peak(ln_tau, resistance, ln_tau0, beta)
    return y


def multi_zarc(ln_tau, *params):
    """多峰 ZARC 叠加模型：每峰 3 个自由度 [R, ln τ₀, α]。"""
    y = np.zeros_like(ln_tau)
    for i in range(0, len(params), 3):
        resistance, ln_tau0, alpha = params[i:i + 3]
        y += zarc_peak(ln_tau, resistance, ln_tau0, alpha)
    return y


def peak_curve(ln_tau, model, params) -> np.ndarray:
    if model == "ZARC (Cole-Cole)":
        return zarc_peak(ln_tau, params["R"], params["ln_tau0"], params["alpha"])
    if model == "Cole-Davidson (CD)":
        return cole_davidson_peak(ln_tau, params["R"], params["ln_tau0"], params["beta"])
    return pseudo_voigt_func(ln_tau, params["amp"], params["ln_tau"], params["sigma"], params["eta"])


def peak_area(ln_tau, model, params) -> float:
    """∫γ dlnτ：即该峰贡献的极化阻抗（ZARC 下应等于 R，可用于自检）。"""
    curve = peak_curve(ln_tau, model, params)
    return float(np.sum(curve) * (ln_tau[1] - ln_tau[0]))


PARAM_NAMES = {
    "Pseudo-Voigt": ("amp", "ln_tau", "sigma", "eta"),
    "ZARC (Cole-Cole)": ("R", "ln_tau0", "alpha"),
    "Cole-Davidson (CD)": ("R", "ln_tau0", "beta"),
}

# 每个峰的自由度数目：伪 Voigt 4 个，物理核 3 个
_PARAMS_PER_PEAK = {"Pseudo-Voigt": 4, "ZARC (Cole-Cole)": 3, "Cole-Davidson (CD)": 3}


# ----------------------------------------------------------------- 拟合
@dataclass
class PeakComponent:
    params: dict
    curve: np.ndarray
    area: float
    errors: dict = field(default_factory=dict)

    @property
    def tau(self) -> float:
        return float(np.exp(self.params.get("ln_tau", self.params.get("ln_tau0", 0.0))))


@dataclass
class PeakFit:
    model: str
    x: np.ndarray
    y: np.ndarray
    components: list
    total: np.ndarray
    r2: float
    aic: float
    bic: float
    n_peaks: int
    n_params: int
    success: bool
    message: str = ""

    def as_peak_param_matrix(self) -> np.ndarray:
        """给界面用的 (n, 4) 参数矩阵：前 3 列语义在两种模型下一致。

        [峰高, ln τ₀, 等效宽度(σ_eq), 第 4 参数]；伪 Voigt 下第 4 列是 η，
        ZARC 下是 α。这样交互拖拽（峰高/峰位）与 ECM 看板（τ₀）无需区分模型。
        """
        rows = []
        for component in self.components:
            params = component.params
            if self.model in ("ZARC (Cole-Cole)", "Cole-Davidson (CD)"):
                height = float(np.max(component.curve))
                shape_name = "alpha" if self.model == "ZARC (Cole-Cole)" else "beta"
                rows.append([height, params["ln_tau0"], equivalent_sigma(self.x, component.curve),
                             params[shape_name]])
            else:
                rows.append([params["amp"], params["ln_tau"], params["sigma"], params["eta"]])
        return np.array(rows, dtype=float)


def equivalent_sigma(x, curve) -> float:
    """由曲线的半高全宽反推一个"等效高斯宽度"，仅用于显示与交互。"""
    peak = float(np.max(curve))
    if peak <= 0:
        return SIGMA_BOUNDS[0]
    above = np.asarray(curve) >= peak / 2.0
    if not np.any(above):
        return SIGMA_BOUNDS[0]
    x_above = np.asarray(x)[above]
    fwhm = float(x_above.max() - x_above.min())
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return float(np.clip(sigma, *SIGMA_BOUNDS))


def _initial_params(x, y, model, init_taus, max_value):
    p0, lower, upper = [], [], []
    for tau in init_taus:
        mu = float(np.log(tau))
        nearest = int(np.argmin(np.abs(x - mu)))
        amp_init = max(float(y[nearest]), max_value * 0.1)
        if model == "ZARC (Cole-Cole)":
            # 初值必须落在上界内：ZARC 的 γ 峰高比 R 大（≈R·sin(απ)/(2π(1+cos απ))），
            # 直接用 π·峰高 会越过 upper = 2.5·max(y) 让 curve_fit 直接报错。
            p0.extend([min(amp_init, max_value), mu, 0.8])
            lower.extend([0.0, mu - _TAU_WINDOW, 0.05])
            upper.extend([max(max_value * 2.5, 10.0), mu + _TAU_WINDOW, ALPHA_MAX])
        elif model == "Cole-Davidson (CD)":
            # CD 是格子平均后的不对称峰，峰高与 R 同量级（β→1 时趋于尖峰）
            p0.extend([min(amp_init, max_value), mu, 0.7])
            lower.extend([0.0, mu - _TAU_WINDOW, BETA_BOUNDS[0]])
            upper.extend([max(max_value * 2.5, 10.0), mu + _TAU_WINDOW, BETA_BOUNDS[1]])
        else:
            p0.extend([amp_init, mu, 0.5, 0.25])
            lower.extend([0.0, mu - _TAU_WINDOW, SIGMA_BOUNDS[0], 0.0])
            upper.extend([max(max_value * 2.5, 10.0), mu + _TAU_WINDOW, SIGMA_BOUNDS[1], 1.0])
    return p0, lower, upper


def _initial_candidates(x, y, model, init_taus, max_value):
    """物理核（ZARC / CD）的初值候选集。

    为什么需要多起点：这两个模型的峰形在参数端很"尖"（CD 在 τ₀ 处甚至可积发散到极限），
    单个初值容易让 curve_fit 陷进局部极小 —— 实测 CD β=0.7 用单起点会拟合出
    R=205（真值 100）、r²=0.88，而且用**模型自己生成的曲线**都拟合不回来。
    做法：形状参数扫几个值，并额外提供"把 τ₀ 贴到最近的实测局部极大"的初值。
    """
    candidates = [_initial_params(x, y, model, init_taus, max_value)]
    if model == "Pseudo-Voigt":
        return candidates

    if model == "ZARC (Cole-Cole)":
        shape_values = (0.45, 0.65, 0.85, ALPHA_MAX)
        slots = [0, 2]          # [R, ln τ₀, α] -> 形状参数在第 3 个位置
    else:
        shape_values = (0.45, 0.6, 0.75, 0.9)
        slots = [0, 2]
    stride = _PARAMS_PER_PEAK[model]

    # 实测曲线上的局部极大（用于把 τ₀ 放对位置）
    peaks = []
    if y.size >= 3:
        for index in range(1, y.size - 1):
            if y[index] >= y[index - 1] and y[index] >= y[index + 1] and y[index] > 0:
                peaks.append(float(x[index]))

    for shape in shape_values:
        p0, lower, upper = _initial_params(x, y, model, init_taus, max_value)
        for base in range(slots[0], len(p0), stride):
            p0[base + 2] = float(min(max(shape, lower[base + 2]), upper[base + 2]))
        candidates.append((list(p0), list(lower), list(upper)))
        if peaks:
            p0b, lowerb, upperb = list(p0), list(lower), list(upper)
            for position, base in enumerate(range(slots[0], len(p0), stride)):
                if position < len(peaks):
                    p0b[base + 1] = float(np.clip(peaks[position],
                                                  lowerb[base + 1], upperb[base + 1]))
            candidates.append((p0b, lowerb, upperb))
    return candidates


def fit_peaks(x, y, model=DEFAULT_PEAK_MODEL, init_taus=None, maxfev=3000) -> PeakFit:
    """用指定峰形拟合 DRT 曲线；返回含各峰曲线、面积、R² 与信息准则的结果。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    init_taus = [float(t) for t in (init_taus or [])]
    if model not in PEAK_MODELS:
        raise ValueError(f"未知峰形模型 {model!r}，可选 {PEAK_MODELS}")
    if not init_taus:
        raise ValueError("至少需要一个峰位初值（init_taus）")

    max_value = float(np.max(y)) if y.size else 1.0
    function = {
        "ZARC (Cole-Cole)": multi_zarc,
        "Cole-Davidson (CD)": multi_cole_davidson,
    }.get(model, multi_pseudo_voigt)
    stride = _PARAMS_PER_PEAK[model]

    best = None
    failure_message = ""
    for p0, lower, upper in _initial_candidates(x, y, model, init_taus, max_value):
        try:
            candidate, covariance = curve_fit(
                function, x, y, p0=p0, bounds=(lower, upper), maxfev=maxfev)
        except Exception as exc:          # 单个起点失败不影响其它起点
            failure_message = f"峰形拟合未收敛: {exc}"
            continue
        residual = y - function(x, *candidate)
        ss_res = float(np.sum(residual ** 2))
        if best is None or ss_res < best[0]:
            best = (ss_res, candidate, covariance)

    if best is None:                      # 所有起点都失败：退回初值，但如实标记
        p0, lower, upper = _initial_candidates(x, y, model, init_taus, max_value)[0]
        popt = np.array(p0, dtype=float)
        perr = np.zeros_like(popt)
        success = False
        message = failure_message or "峰形拟合未收敛"
    else:
        _, popt, pcov = best
        perr = np.sqrt(np.diag(pcov)) if pcov is not None else np.zeros_like(popt)
        success, message = True, ""

    names = PARAM_NAMES[model]
    order = np.argsort(popt[1::stride])
    components = []
    for position in order:
        block = slice(position * stride, (position + 1) * stride)
        params = {name: float(value) for name, value in zip(names, popt[block])}
        errors = {name: float(value) for name, value in zip(names, perr[block])}
        curve = peak_curve(x, model, params)
        components.append(PeakComponent(
            params=params, curve=curve,
            area=float(np.sum(curve) * (x[1] - x[0])), errors=errors,
        ))

    if model == "Cole-Davidson (CD)" and success:
        # CD 的分布只存在于 τ<τ₀ 一侧；若网格没覆盖住尾部，曲线积分会明显小于 R
        truncated = [
            (index + 1, component.area, component.params["R"])
            for index, component in enumerate(components)
            if component.params["R"] > 0
            and component.area < 0.9 * component.params["R"]
        ]
        if truncated:
            note = ", ".join(f"峰{i}: ∫γ={area:.3g} < R={res:.3g}" for i, area, res in truncated)
            message = (message + " | " if message else "") + (
                f"CD 分布被网格截断（{note}）；这通常意味着该过程的弛豫时间分布伸出了可测频段，"
                "面积不能当作电阻用"
            )

    total = np.sum([component.curve for component in components], axis=0)
    residual = y - total
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    n_points = int(x.size)
    n_params = int(len(popt))
    # 高斯误差假设下的信息准则（小样本修正版 AICc 用于 AIC）
    safe_ss = max(ss_res, 1e-300)
    aic = n_points * np.log(safe_ss / n_points) + 2 * n_params
    if n_points - n_params - 1 > 0:
        aic += (2 * n_params * (n_params + 1)) / (n_points - n_params - 1)
    bic = n_points * np.log(safe_ss / n_points) + n_params * np.log(n_points)

    return PeakFit(
        model=model, x=x, y=y, components=components, total=total,
        r2=float(r2), aic=float(aic), bic=float(bic),
        n_peaks=len(components), n_params=n_params, success=success, message=message,
    )


def select_peak_count(x, y, model=DEFAULT_PEAK_MODEL, counts=(1, 2, 3, 4, 5), criterion="BIC",
                      init_taus=None):
    """按信息准则选择峰数；返回 (最优拟合, 对照表)。

    `init_taus` 给定时只用其中的前 n 个作为初值（保持与交互式峰位一致）；
    未给定时在数据范围内自动铺 n 个初值。
    """
    if criterion not in ("AIC", "BIC"):
        raise ValueError("criterion 只能是 'AIC' 或 'BIC'")

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    table, best = [], None
    for count in counts:
        if init_taus is not None and len(init_taus) >= count:
            seeds = list(init_taus)[:count]
        else:
            seeds = _spread_initial_taus(x, y, count)
        try:
            candidate = fit_peaks(x, y, model=model, init_taus=seeds)
        except Exception as exc:
            table.append({"n_peaks": count, "r2": float("nan"), "aic": float("inf"),
                          "bic": float("inf"), "message": str(exc)})
            continue
        score = candidate.aic if criterion == "AIC" else candidate.bic
        table.append({"n_peaks": count, "r2": candidate.r2, "aic": candidate.aic,
                      "bic": candidate.bic, "message": candidate.message})
        if best is None or score < best[0]:
            best = (score, candidate)
    if best is None:
        raise ValueError("所有峰数候选都拟合失败")
    return best[1], table


def _spread_initial_taus(x, y, count):
    """在 γ 较大的区域内铺 count 个峰位初值（无交互信息时的兜底）。"""
    order = np.argsort(y)[::-1]
    top = np.sort(x[order[:max(count * 4, count)]])
    if count == 1:
        return [float(np.exp(x[int(np.argmax(y))]))]
    picks = np.linspace(top.min(), top.max(), count)
    return [float(np.exp(value)) for value in picks]
