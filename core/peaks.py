# core/peaks.py
"""分峰模型与峰数选择。

设计要点：**默认仍是经验伪 Voigt**，物理核（ZARC / Cole-Cole）是**可选**项，
两者共用同一套拟合、面积、误差与峰数选择逻辑，调用方只换一个模型名。

    PEAK_MODELS = ("Pseudo-Voigt", "ZARC (Cole-Cole)")

ZARC 峰形（已用 DRT 积分反算阻抗验证，相对偏差 ~1e-12，且 ∫γ dlnτ = R）：

    Z(ω) = R / (1 + (jωτ₀)^α)
    γ(ln τ) = (R / 2π) · sin(απ) / ( cosh(α·(ln τ − ln τ₀)) + cos(απ) )

注意 α 上限钳到 0.999：α = 1 时 ZARC 退化为 Debye（δ 峰），公式在该点为 0/0。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

PEAK_MODELS = ("Pseudo-Voigt", "ZARC (Cole-Cole)")
DEFAULT_PEAK_MODEL = "Pseudo-Voigt"

ALPHA_MAX = 0.999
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
    return pseudo_voigt_func(ln_tau, params["amp"], params["ln_tau"], params["sigma"], params["eta"])


def peak_area(ln_tau, model, params) -> float:
    """∫γ dlnτ：即该峰贡献的极化阻抗（ZARC 下应等于 R，可用于自检）。"""
    curve = peak_curve(ln_tau, model, params)
    return float(np.sum(curve) * (ln_tau[1] - ln_tau[0]))


PARAM_NAMES = {
    "Pseudo-Voigt": ("amp", "ln_tau", "sigma", "eta"),
    "ZARC (Cole-Cole)": ("R", "ln_tau0", "alpha"),
}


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
            if self.model == "ZARC (Cole-Cole)":
                height = float(np.max(component.curve))
                rows.append([height, params["ln_tau0"], equivalent_sigma(self.x, component.curve),
                             params["alpha"]])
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
        else:
            p0.extend([amp_init, mu, 0.5, 0.25])
            lower.extend([0.0, mu - _TAU_WINDOW, SIGMA_BOUNDS[0], 0.0])
            upper.extend([max(max_value * 2.5, 10.0), mu + _TAU_WINDOW, SIGMA_BOUNDS[1], 1.0])
    return p0, lower, upper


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
    p0, lower, upper = _initial_params(x, y, model, init_taus, max_value)
    function = multi_zarc if model == "ZARC (Cole-Cole)" else multi_pseudo_voigt
    stride = 3 if model == "ZARC (Cole-Cole)" else 4

    try:
        popt, pcov = curve_fit(function, x, y, p0=p0, bounds=(lower, upper), maxfev=maxfev)
        perr = np.sqrt(np.diag(pcov)) if pcov is not None else np.zeros_like(popt)
        success, message = True, ""
    except Exception as exc:  # 拟合失败：退回初值，但如实标记
        popt = np.array(p0, dtype=float)
        perr = np.zeros_like(popt)
        success, message = False, f"峰形拟合未收敛: {exc}"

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
