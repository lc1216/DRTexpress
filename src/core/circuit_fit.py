# src/core/circuit_fit.py
"""EIS 等效电路拟合（复数非线性最小二乘，CNLS）。

本模块独立于 Qt：只做电路建模、加权拟合、参数不确定度与拟合优度计算，
界面（`modules/circuit_fit.py`）只负责加载数据、展示与导出。

约定
----
* 频率单位 Hz，`omega = 2π f`；阻抗为复数 Z = Z' + jZ''（容性为负）。
* 每个模型写成一个物理可解释的 Z(jω)：

  ===================  =====================================================
  key                  电路（串联）与公式
  ===================  =====================================================
  ``R(RC)``            Rs + Rct / (1 + jω Rct Cdl)（图示：R_CT ∥ C_DL）
  ``R(RQ)``            Rs + Rct / (1 + (jωτ)^α)
  ``R(RQ)(RQ)``        Rs + R1/(1 + (jωτ1)^α1) + R2/(1 + (jωτ2)^α2)
  ``R(RQ)W``           Rs + Rct/(1 + (jωτ)^α) + σw / sqrt(jω)
  ===================  =====================================================

  `R(RC)` 是理想双电层电容 `Cdl` 与 `Rct` 并联后再串 `Rs`，与常见 Nyquist
  图中的 `Rs + (Rct ∥ Cdl)` 一致（参数直接为 Rct 与 Cdl，便于按图读数），
  也是界面与核心的默认模型。其余模型的 R∥CPE 支路写成 `(jωτ)^α` 形式，便于给 τ 设合理边界；CPE 系数由
  `Q = τ^α / R` 换算（Y_CPE = Q (jω)^α，单位 F·s^(α-1)），同时报告特征频率
  `f0 = 1/(2πτ)`。Warburg 系数 σw 的单位为 Ω·s^(-1/2)。

* 优化在变换空间进行：所有正参数（R、τ、Cdl、σw）用 log10 缩放，α 保持线性
  （0 < α ≤ 1）。每个参数都有物理上下界，避免负电阻、负时间常数与非物理 α。
* 多起点：用数据启发式初值 + 若干 τ/电阻分配不同的起点，取加权代价最小者，
  降低非线性最小二乘落入局部极小的风险。
* 加权方式（残差实部与虚部分量分别加权后堆叠）：
    - uniform：等权；
    - modulus（默认）：w = 1/|Z|；
    - proportional：w = 1/|Z|²。
* 拟合优度：RMSE（|Z| 量纲）、相对 RMSE、R² 与加权 χ²。参数标准误差由
  Jacobian 协方差（按自由度校正）给出；log 参数用 delta 方法换算回实际单位。
  当奇异/自由度不足时标准误差为 NaN（不伪造数值）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

# ------------------------------------------------------------------ 加权方式
WEIGHTINGS: Dict[str, str] = {
    "uniform": "Uniform（等权）",
    "modulus": "Modulus（1/|Z|）",
    "proportional": "Proportional（1/|Z|²）",
}
DEFAULT_WEIGHTING = "modulus"
DEFAULT_MODEL_KEY = "R(RC)"


@dataclass(frozen=True)
class ParamSpec:
    """一个拟合参数的定义与物理边界。"""

    name: str
    unit: str
    lower: float
    upper: float
    log_scale: bool = True
    description: str = ""


@dataclass(frozen=True)
class CircuitModel:
    """一个等效电路模型：参数定义 + 复阻抗计算函数。"""

    key: str
    label: str
    description: str
    params: Tuple[ParamSpec, ...]
    evaluator: Callable[[Sequence[float], np.ndarray], np.ndarray]

    def evaluate(self, values: Sequence[float], omega: np.ndarray) -> np.ndarray:
        return np.asarray(self.evaluator([float(v) for v in values],
                                         np.asarray(omega, dtype=float)), dtype=complex)


def _r_spec(name: str) -> ParamSpec:
    return ParamSpec(name, "Ω", 1e-6, 1e7, True, "电阻")


def _tau_spec(name: str) -> ParamSpec:
    return ParamSpec(name, "s", 1e-9, 1e6, True, "特征时间常数 τ = (R·Q)^(1/α)")


def _alpha_spec(name: str) -> ParamSpec:
    return ParamSpec(name, "-", 0.1, 1.0, False, "CPE 指数 α（1 = 理想电容）")


def _c_spec(name: str) -> ParamSpec:
    return ParamSpec(name, "F", 1e-15, 1e3, True, "双电层电容 C_DL（理想电容）")


def _eval_r_rc(values: Sequence[float], omega: np.ndarray) -> np.ndarray:
    rs, rct, cdl = values
    return rs + rct / (1.0 + 1j * omega * rct * cdl)


def _eval_r_rq(values: Sequence[float], omega: np.ndarray) -> np.ndarray:
    rs, rct, tau, alpha = values
    return rs + rct / (1.0 + np.power(1j * omega * tau, alpha))


def _eval_r_rq_rq(values: Sequence[float], omega: np.ndarray) -> np.ndarray:
    rs, r1, tau1, alpha1, r2, tau2, alpha2 = values
    return (rs
            + r1 / (1.0 + np.power(1j * omega * tau1, alpha1))
            + r2 / (1.0 + np.power(1j * omega * tau2, alpha2)))


def _eval_r_rq_w(values: Sequence[float], omega: np.ndarray) -> np.ndarray:
    rs, rct, tau, alpha, sigma_w = values
    return (rs
            + rct / (1.0 + np.power(1j * omega * tau, alpha))
            + sigma_w / np.sqrt(1j * omega))


CIRCUIT_MODELS: Dict[str, CircuitModel] = {
    "R(RC)": CircuitModel(
        key="R(RC)",
        label="R(RC) — Rs + Rct∥Cdl（理想电容器，图示电路）",
        description=("Rs + (R_CT ∥ C_DL)：Rs + Rct/(1 + jω·Rct·Cdl)，即图示电路；"
                     "Cdl 为理想双电层电容。"),
        params=(_r_spec("Rs"), _r_spec("Rct"), _c_spec("Cdl")),
        evaluator=_eval_r_rc,
    ),
    "R(RQ)": CircuitModel(
        key="R(RQ)",
        label="R(RQ) — Rs + Rct∥CPE（单时间常数）",
        description="一个 ZARC 支路（R∥CPE）串 Rs：Rs + Rct/(1+(jωτ)^α)。",
        params=(_r_spec("Rs"), _r_spec("Rct"), _tau_spec("tau"), _alpha_spec("alpha")),
        evaluator=_eval_r_rq,
    ),
    "R(RQ)(RQ)": CircuitModel(
        key="R(RQ)(RQ)",
        label="R(RQ)(RQ) — Rs + 两个 R∥CPE 支路",
        description="两个 ZARC 支路串联：Rs + R1/(1+(jωτ1)^α1) + R2/(1+(jωτ2)^α2)。",
        params=(_r_spec("Rs"), _r_spec("R1"), _tau_spec("tau1"), _alpha_spec("alpha1"),
                _r_spec("R2"), _tau_spec("tau2"), _alpha_spec("alpha2")),
        evaluator=_eval_r_rq_rq,
    ),
    "R(RQ)W": CircuitModel(
        key="R(RQ)W",
        label="R(RQ)W — Randles + Warburg（W 串联）",
        description="Rs + Rct/(1+(jωτ)^α) + σw/√(jω)：一个 ZARC 支路串半无限 Warburg。",
        params=(_r_spec("Rs"), _r_spec("Rct"), _tau_spec("tau"), _alpha_spec("alpha"),
                ParamSpec("sigma_w", "Ω·s^(-1/2)", 1e-8, 1e7, True, "Warburg 系数 σw")),
        evaluator=_eval_r_rq_w,
    ),
}
CIRCUIT_MODEL_CHOICES: Tuple[Tuple[str, str], ...] = tuple(
    (model.label, key) for key, model in CIRCUIT_MODELS.items()
)


@dataclass
class CircuitFitResult:
    """一次等效电路拟合的完整结果。"""

    model_key: str
    model_label: str
    params: Dict[str, float]
    stderr: Dict[str, float]
    derived: Dict[str, float]
    freq: np.ndarray
    z_exp: np.ndarray
    z_fit: np.ndarray
    residuals: np.ndarray
    weighting: str
    rmse: float
    rmse_rel: float
    r2: float
    chi2: float
    dof: int
    reduced_chi2: float
    success: bool
    status: int
    message: str
    nfev: int
    n_starts: int
    initial_params: Dict[str, float] = field(default_factory=dict)

    @property
    def model(self) -> CircuitModel:
        return CIRCUIT_MODELS[self.model_key]

    def derived_rows(self) -> List[Tuple[str, float, str]]:
        """派生量的 (名称, 数值, 单位) 列表（UI/导出用）。"""
        rows: List[Tuple[str, float, str]] = []
        for name, value in self.derived.items():
            if name.startswith("f0_"):
                branch = name[3:].split("_")[0]
                rows.append((f"f0 (branch {branch})", value, "Hz"))
            elif name.startswith("Q"):
                branch = name[1:]
                rows.append((f"CPE Q (branch {branch})", value, "F·s^(α-1)"))
            else:
                rows.append((name, value, ""))
        return rows

    def summary_lines(self) -> List[str]:
        """可直接写进日志/报告的多行摘要。"""
        lines = [
            f"Model: {self.model_label}",
            f"Weighting: {self.weighting} | R2 = {self.r2:.6f}",
            f"RMSE = {self.rmse:.6g} Ω | relative RMSE = {self.rmse_rel:.6g}",
        ]
        for spec in self.model.params:
            err = self.stderr.get(spec.name, float("nan"))
            err_text = f" ± {err:.3g}" if np.isfinite(err) else ""
            lines.append(f"{spec.name} = {self.params[spec.name]:.6g}{err_text} {spec.unit}")
        for label, value, unit in self.derived_rows():
            lines.append(f"{label} = {value:.6g} {unit}")
        return lines


# ------------------------------------------------------------------ 数据与初值
def _weight_array(z: np.ndarray, weighting: str) -> np.ndarray:
    if weighting == "uniform":
        return np.ones(z.shape, dtype=float)
    mags = np.abs(z)
    eps = np.finfo(float).tiny
    if weighting == "modulus":
        return 1.0 / np.maximum(mags, eps)
    if weighting == "proportional":
        return 1.0 / np.maximum(mags * mags, eps)
    raise ValueError(f"未知加权方式 {weighting!r}；可选: {', '.join(WEIGHTINGS)}")


def _positive_guess(value: float, spec: ParamSpec) -> float:
    """把启发式初值夹到参数边界内（留一点余量，保证严格可行）。"""
    lo = max(spec.lower, 1e-12)
    hi = max(spec.upper, lo * 1.000001)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = lo
    if not np.isfinite(number) or number <= 0:
        number = lo
    return float(np.clip(number, lo * 1.000001, hi * 0.999999))


def _initial_guesses(freq: np.ndarray, z: np.ndarray, model_key: str) -> List[Dict[str, float]]:
    """数据启发式的多起点初值（键为参数名）。"""
    re = np.real(z)
    neg_im = -np.imag(z)
    mags = np.abs(z)
    f_max = float(np.max(freq))
    f_min = float(np.min(freq))
    high_idx = int(np.argmax(freq))
    rs = float(re[high_idx])
    if not np.isfinite(rs) or rs <= 0:
        rs = max(1e-4, 0.05 * float(np.max(mags)))
    r_span = float(np.max(re) - rs)
    if not np.isfinite(r_span) or r_span <= 0:
        r_span = max(1e-3, 0.5 * float(np.max(mags)))
    if np.any(neg_im > 0):
        peak_idx = int(np.argmax(neg_im))
        f_peak = float(freq[peak_idx])
        if not np.isfinite(f_peak) or f_peak <= 0:
            f_peak = float(np.sqrt(f_max * f_min))
    else:
        f_peak = float(np.sqrt(f_max * f_min))
    tau_peak = 1.0 / (2.0 * np.pi * max(f_peak, 1e-12))
    tau_fast = 1.0 / (2.0 * np.pi * max(f_max, 1e-12))
    tau_slow = 1.0 / (2.0 * np.pi * max(f_min, 1e-12))

    if model_key == "R(RC)":
        # 单一理想 RC 只有一个时间常数。真实谱的 -Im 最大点可能落在频段边界
        # （例如低频扩散尾巴），所以除了峰值启发式初值，还在整个测量频段上扫描 τ，
        # 给多起点优化覆盖不同量级的时间常数。
        tau_lo = max(min(tau_fast, tau_slow), 1e-9)
        tau_hi = max(max(tau_fast, tau_slow), tau_lo * 10.0)
        tau_hi = min(tau_hi, 1e6)
        tau_grid = np.geomspace(tau_lo, tau_hi, 7)
        peak_amp = float(np.max(neg_im)) if neg_im.size else 0.0
        rct_peak = (2.0 * peak_amp if np.isfinite(peak_amp) and peak_amp > 0
                    else r_span)
        guesses: List[Dict[str, float]] = []
        for index, tau_candidate in enumerate(tau_grid):
            rct_candidate = r_span if index % 2 == 0 else rct_peak
            guesses.append({
                "Rs": rs, "Rct": rct_candidate,
                "Cdl": tau_candidate / rct_candidate,
            })
        for factor in (0.3, 1.0, 3.0):
            guesses.append({
                "Rs": rs, "Rct": rct_peak,
                "Cdl": tau_peak * factor / rct_peak,
            })
        return guesses

    if model_key == "R(RQ)":
        return [
            {"Rs": rs, "Rct": r_span, "tau": tau_peak, "alpha": 0.85},
            {"Rs": rs, "Rct": r_span * 1.2, "tau": tau_peak * 0.3, "alpha": 0.80},
            {"Rs": rs, "Rct": r_span * 0.8, "tau": tau_peak * 3.0, "alpha": 0.90},
            {"Rs": rs * 0.5, "Rct": r_span * 1.5, "tau": tau_peak, "alpha": 0.65},
        ]

    if model_key == "R(RQ)(RQ)":
        lo_tau = max(1e-9, tau_fast * 0.5)
        hi_tau = min(1e6, tau_slow * 2.0)
        if hi_tau <= lo_tau:
            hi_tau = lo_tau * 10.0
        grid = np.geomspace(lo_tau, hi_tau, 4)
        pairs = [
            (float(grid[0]), float(grid[2])),
            (float(grid[1]), float(grid[3])),
            (float(grid[0]), float(grid[3])),
            (float(grid[1]), float(grid[2])),
        ]
        splits = [(0.5, 0.5), (0.7, 0.3)]
        guesses: List[Dict[str, float]] = []
        for index, (tau1, tau2) in enumerate(pairs):
            split = splits[index % len(splits)]
            guesses.append({
                "Rs": rs,
                "R1": r_span * split[0], "tau1": tau1, "alpha1": 0.85,
                "R2": r_span * split[1], "tau2": tau2, "alpha2": 0.80,
            })
        guesses.append({
            "Rs": rs, "R1": r_span * 0.4, "tau1": tau_peak * 0.2, "alpha1": 0.9,
            "R2": r_span * 0.6, "tau2": tau_peak * 2.0, "alpha2": 0.75,
        })
        return guesses

    # R(RQ)W：用低频虚部估计 Warburg 系数初值：Im(Z_W) = -σw/√(2ω)
    omega = 2.0 * np.pi * freq
    low_cut = np.argsort(freq)[: max(3, len(freq) // 4)]
    sigma_samples = -np.imag(z[low_cut]) * np.sqrt(2.0 * omega[low_cut])
    sigma_samples = sigma_samples[np.isfinite(sigma_samples) & (sigma_samples > 0)]
    sigma_base = float(np.median(sigma_samples)) if sigma_samples.size else 0.1 * r_span / np.sqrt(
        max(2.0 * np.pi * f_min, 1e-12))
    return [
        {"Rs": rs, "Rct": r_span, "tau": tau_peak, "alpha": 0.85, "sigma_w": sigma_base},
        {"Rs": rs, "Rct": r_span * 1.2, "tau": tau_peak * 0.5, "alpha": 0.80,
         "sigma_w": sigma_base * 0.4},
        {"Rs": rs, "Rct": r_span * 0.8, "tau": tau_peak * 2.0, "alpha": 0.90,
         "sigma_w": sigma_base * 2.0},
    ]


# ------------------------------------------------------------------ 拟合核心
def fit_circuit(freq, z, model_key: str = DEFAULT_MODEL_KEY, weighting: str = DEFAULT_WEIGHTING,
                loss: str = "linear", max_nfev: int = 4000) -> CircuitFitResult:
    """用复数非线性最小二乘拟合 EIS 等效电路。

    参数
    ----
    freq, z : 频率 (Hz) 与复阻抗 Z' + jZ''。非正/非有限频点或非有限阻抗会被丢弃；
              有效点数不足或自由度不够时抛 ValueError。
    model_key : `CIRCUIT_MODELS` 的键（见 `CIRCUIT_MODEL_CHOICES`）。
    weighting : `WEIGHTINGS` 的键（uniform / modulus / proportional）。
    loss : 传给 `scipy.optimize.least_squares` 的 loss（默认 linear；可设 soft_l1 提高抗离群点能力）。
    max_nfev : 每个起点的最大函数评估次数。

    返回 `CircuitFitResult`；所有起点都失败时抛 RuntimeError。
    """
    if model_key not in CIRCUIT_MODELS:
        raise ValueError(f"未知电路模型 {model_key!r}；可选: {', '.join(CIRCUIT_MODELS)}")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"未知加权方式 {weighting!r}；可选: {', '.join(WEIGHTINGS)}")
    model = CIRCUIT_MODELS[model_key]

    freq_arr = np.asarray(freq, dtype=float).ravel()
    z_arr = np.asarray(z, dtype=complex).ravel()
    if freq_arr.shape != z_arr.shape:
        raise ValueError("freq 与 z 长度不一致")
    mask = (np.isfinite(freq_arr) & (freq_arr > 0)
            & np.isfinite(np.real(z_arr)) & np.isfinite(np.imag(z_arr)))
    freq_arr = freq_arr[mask]
    z_arr = z_arr[mask]
    n_points = int(freq_arr.size)
    n_params = len(model.params)
    dof = 2 * n_points - n_params
    if n_points < 3:
        raise ValueError(f"有效频点不足（{n_points} 个），至少需要 3 个点才能拟合 {model_key}")
    if dof <= 0:
        raise ValueError(f"{model_key} 有 {n_params} 个参数，但只有 {n_points} 个频点，"
                         "自由度不足，无法可靠拟合")

    omega = 2.0 * np.pi * freq_arr
    weights = _weight_array(z_arr, weighting)
    lower_x = np.array([
        np.log10(spec.lower) if spec.log_scale else spec.lower for spec in model.params])
    upper_x = np.array([
        np.log10(spec.upper) if spec.log_scale else spec.upper for spec in model.params])
    span_x = upper_x - lower_x
    margin_x = np.maximum(span_x * 1e-9, 1e-12)

    def to_physical(x: np.ndarray) -> List[float]:
        values = []
        for index, spec in enumerate(model.params):
            values.append(float(10.0 ** x[index] if spec.log_scale else x[index]))
        return values

    def residual(x: np.ndarray) -> np.ndarray:
        try:
            z_calc = model.evaluate(to_physical(x), omega)
            diff = (z_calc - z_arr) * weights
            if not np.all(np.isfinite(diff)):
                return np.full(2 * n_points, 1e12)
            return np.concatenate([diff.real, diff.imag])
        except (FloatingPointError, OverflowError, ValueError):
            return np.full(2 * n_points, 1e12)

    def to_x_start(guess: Dict[str, float]) -> np.ndarray:
        x = np.empty(n_params)
        for index, spec in enumerate(model.params):
            value = _positive_guess(guess.get(spec.name, spec.lower), spec)
            x[index] = np.log10(value) if spec.log_scale else value
        return np.clip(x, lower_x + margin_x, upper_x - margin_x)

    best = None
    best_start = None
    failures: List[str] = []
    guesses = _initial_guesses(freq_arr, z_arr, model_key)
    for guess in guesses:
        x0 = to_x_start(guess)
        try:
            candidate = least_squares(
                residual, x0, bounds=(lower_x, upper_x), method="trf",
                x_scale="jac", max_nfev=max(120, int(max_nfev)), loss=loss,
            )
        except Exception as exc:               # noqa: BLE001 - scipy 失败时尝试下一个起点
            failures.append(f"{type(exc).__name__}: {exc}")
            continue
        if not np.all(np.isfinite(candidate.x)) or not np.isfinite(candidate.cost):
            failures.append("non-finite candidate")
            continue
        if best is None or candidate.cost < best.cost:
            best = candidate
            best_start = guess
    if best is None:
        detail = f"（{'；'.join(failures[:2])}）" if failures else ""
        raise RuntimeError(f"电路拟合未能收敛{detail}")

    x_best = best.x
    values = to_physical(x_best)
    params = {spec.name: values[index] for index, spec in enumerate(model.params)}
    z_fit = model.evaluate(values, omega)
    residuals = z_fit - z_arr
    res_mag = np.abs(residuals)
    rmse = float(np.sqrt(np.mean(res_mag ** 2)))
    rmse_rel = float(np.sqrt(np.mean((res_mag / np.maximum(np.abs(z_arr), 1e-30)) ** 2)))
    mean_z = np.mean(z_arr)
    ss_tot = float(np.sum(np.abs(z_arr - mean_z) ** 2))
    r2 = float(1.0 - np.sum(res_mag ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    chi2 = float(np.sum(residual(x_best) ** 2))
    reduced_chi2 = float(chi2 / dof)

    stderr: Dict[str, float] = {spec.name: float("nan") for spec in model.params}
    try:
        jac = np.asarray(best.jac, dtype=float)
        covariance = np.linalg.inv(jac.T @ jac) * reduced_chi2
    except (np.linalg.LinAlgError, ValueError):
        covariance = None
    if covariance is not None and np.all(np.isfinite(covariance)):
        for index, spec in enumerate(model.params):
            variance = float(covariance[index, index])
            if variance < 0 or not np.isfinite(variance):
                continue
            if spec.log_scale:
                stderr[spec.name] = float(params[spec.name] * np.log(10.0) * np.sqrt(variance))
            else:
                stderr[spec.name] = float(np.sqrt(variance))

    # 派生量（不参与拟合）：RC 的 f0 = 1/(2πRctCdl)；RQ 另有 CPE Q = τ^α/R 与 f0 = 1/(2πτ)
    derived: Dict[str, float] = {}
    if model_key == "R(RC)":
        derived["f0_1_Hz"] = float(1.0 / (2.0 * np.pi * params["Rct"] * params["Cdl"]))
    elif model_key in ("R(RQ)", "R(RQ)W"):
        r_value, tau, alpha = params["Rct"], params["tau"], params["alpha"]
        derived["f0_1_Hz"] = float(1.0 / (2.0 * np.pi * tau))
        derived["Q1"] = float(tau ** alpha / r_value)
    else:
        for branch, (r_name, tau_name, alpha_name) in enumerate(
                (("R1", "tau1", "alpha1"), ("R2", "tau2", "alpha2")), start=1):
            r_value = params[r_name]
            tau = params[tau_name]
            alpha = params[alpha_name]
            derived[f"f0_{branch}_Hz"] = float(1.0 / (2.0 * np.pi * tau))
            derived[f"Q{branch}"] = float(tau ** alpha / r_value)

    initial_params = {
        spec.name: _positive_guess(best_start.get(spec.name, spec.lower), spec)
        for spec in model.params
    } if best_start is not None else {}
    return CircuitFitResult(
        model_key=model_key,
        model_label=model.label,
        params=params,
        stderr=stderr,
        derived=derived,
        freq=freq_arr,
        z_exp=z_arr,
        z_fit=z_fit,
        residuals=residuals,
        weighting=weighting,
        rmse=rmse,
        rmse_rel=rmse_rel,
        r2=r2,
        chi2=chi2,
        dof=dof,
        reduced_chi2=reduced_chi2,
        success=bool(best.success),
        status=int(best.status),
        message=str(best.message),
        nfev=int(best.nfev),
        n_starts=len(guesses),
        initial_params=initial_params,
    )


def export_fit_curve(result: CircuitFitResult, path) -> str:
    """把拟合结果导出为逐频点 CSV（含实测/拟合/残差）；返回路径。"""
    import pandas as pd

    frame = pd.DataFrame({
        "Freq_Hz": result.freq,
        "Zre_exp_Ohm": np.real(result.z_exp),
        "Zim_exp_Ohm": np.imag(result.z_exp),
        "Zre_fit_Ohm": np.real(result.z_fit),
        "Zim_fit_Ohm": np.imag(result.z_fit),
        "Residual_Re_Ohm": np.real(result.residuals),
        "Residual_Im_Ohm": np.imag(result.residuals),
    })
    frame.to_csv(str(path), index=False, float_format="%.10g")
    return str(path)
