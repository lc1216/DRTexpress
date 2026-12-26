# src/core/circuit_search.py
"""EIS 自动建立/筛选候选等效电路（P3）。

本模块在 P1/P2 的电路 DSL 与 `fit_network` 之上提供：

* `default_seed_circuits()`：15 个常用电路的种子库（含当前四个模型及 L / Ws / Wo 变体）；
* `neighbor_circuits()`：用可复现的拓扑操作（加元件、换 CPE/电容、支路内加扩散等）
  从一个电路生成“邻域”电路；
* `diagnose_fit()`：参数边界、相对标准误差、相关矩阵、残差频率结构、重复/频段外 τ 等诊断；
* `information_criteria()`：同一数据/加权/线性损失下的 BIC 与 AICc（n_obs = 2N）；
* `search_circuits()`：先评种子库，再按 BIC 保留靠前的父候选做有限轮邻域扩展（束搜索），
  最后用更多起点精修排序前几名，返回 `CircuitSearchResult`。

诚实边界
--------
* BIC/AICc 中的“似然”是把加权残差平方和当作高斯工作似然；当前 `modulus` 等权不是
  真实测量噪声方差，因此排序是“工作信息准则”，不是严格的测量统计推断。
* 只允许 `loss="linear"` 参与搜索（soft_l1 的 cost 不能直接用于 BIC）；排名不是物理真理，
  必须结合候选的 flags（尤其 residual_structure / high_stderr / near_boundary）判断。
* 每个候选只从 `fit_network` 的自动多起点出发（可选 warm start 精修）；不保证全局最优。
"""

from __future__ import annotations

import logging
import math
import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.circuit_dsl import (
    C, CircuitNode, Element, L, Parallel, Q, R, Series, W, Wo, Ws,
    parallel, series,
)
from core.circuit_fit import (
    DEFAULT_WEIGHTING, WEIGHTINGS, CircuitFitResult, fit_network,
)

_LOGGER = logging.getLogger(__name__)
_INF = float("inf")


# ------------------------------------------------------------------ 配置/结果
@dataclass(frozen=True)
class CircuitSearchConfig:
    """自动搜索的预算与判据（默认值面向常规 50~100 点 EIS 谱）。"""

    weighting: str = DEFAULT_WEIGHTING
    loss: str = "linear"
    max_nfev: int = 4000
    max_elements: int = 6
    max_parameters: int = 10
    min_dof: int = 10
    beam_width: int = 3
    max_rounds: int = 1
    max_evaluated: int = 64
    screen_starts: int = 4
    refine_starts: int = 16
    finalists: int = 5
    use_drt_hints: bool = False

    def __post_init__(self):
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"未知加权方式 {self.weighting!r}；可选: {', '.join(WEIGHTINGS)}")
        if self.loss != "linear":
            raise ValueError("自动搜索的 BIC/AICc 只支持 loss='linear'（soft_l1 不用于模型比较）")
        for name in ("max_nfev", "max_elements", "max_parameters", "beam_width",
                     "max_evaluated", "screen_starts", "refine_starts", "finalists"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} 必须是正整数")
        if self.max_rounds < 0:
            raise ValueError("max_rounds 不能为负")
        if self.min_dof < 0:
            raise ValueError("min_dof 不能为负")


@dataclass
class CircuitCandidate:
    """一个候选电路及其筛选结果。"""

    circuit: CircuitNode
    origin: str
    n_elements: int
    n_params: int
    result: Optional[CircuitFitResult] = None
    bic: float = _INF
    aicc: float = _INF
    delta_bic: float = _INF
    feasible: bool = False
    flags: Tuple[str, ...] = ()
    error: str = ""
    refined: bool = False

    @property
    def formula(self) -> str:
        return self.circuit.formula

    @property
    def canonical(self) -> str:
        return self.circuit.canonical

    @property
    def structure(self) -> str:
        return self.circuit.structure

    def summary_line(self) -> str:
        """一行用于日志/表格的摘要（失败候选也给出原因）。"""
        if self.result is None:
            return f"{self.formula} | 拟合失败: {self.error}"
        flags = ", ".join(self.flags) if self.flags else "无"
        return (f"{self.formula} | BIC={self.bic:.3f} ΔBIC={self.delta_bic:.3f} "
                f"R2={self.result.r2:.6f} p={self.n_params} | flags: {flags}")


@dataclass
class CircuitSearchResult:
    """一次自动搜索的完整输出（候选已按 BIC/可行性排序）。"""

    candidates: List[CircuitCandidate]
    config: CircuitSearchConfig
    tau_hints: Tuple[float, ...] = ()
    n_evaluated: int = 0
    n_refined: int = 0
    rounds_completed: int = 0
    stop_reason: str = ""

    @property
    def best(self) -> Optional[CircuitCandidate]:
        for candidate in self.candidates:
            if candidate.feasible:
                return candidate
        return None

    @property
    def feasible_candidates(self) -> List[CircuitCandidate]:
        return [candidate for candidate in self.candidates if candidate.feasible]

    def summary_lines(self, limit: int = 5) -> List[str]:
        lines = []
        for index, candidate in enumerate(self.candidates[:max(0, int(limit))], start=1):
            lines.append(f"{index}. {candidate.summary_line()}")
        return lines


# ------------------------------------------------------------------ 信息准则
def information_criteria(result: CircuitFitResult) -> Tuple[float, float]:
    """返回 (BIC, AICc)，n_obs = 2N（实部+虚部残差），p = len(result.params)。

    使用 `result.chi2`（同一数据、同一加权下的加权残差平方和）作为工作 SSE：
    ``BIC = n ln(SSE/n) + p ln n``，``AICc = n ln(SSE/n) + 2p + 2p(p+1)/(n−p−1)``。
    非有限 SSE、过度参数化（n−p−1<=0）返回 (inf, inf)。
    """
    n_obs = 2 * int(len(result.freq))
    p = int(len(result.params))
    sse = float(result.chi2)
    if (n_obs <= 1 or not math.isfinite(sse) or sse < 0.0
            or (sse == 0.0 and not math.isfinite(result.r2))):
        return _INF, _INF
    floor = np.finfo(float).tiny
    base = n_obs * math.log(max(sse, floor) / n_obs)
    bic = base + p * math.log(n_obs)
    denominator = n_obs - p - 1
    if denominator <= 0:
        return bic, _INF
    aicc = base + 2.0 * p + 2.0 * p * (p + 1.0) / denominator
    return float(bic), float(aicc)


# ------------------------------------------------------------------ 诊断
def _walk_nodes(circuit: CircuitNode, path: Tuple[int, ...] = ()):
    yield path, circuit
    if not isinstance(circuit, Element):
        for index, child in enumerate(circuit.children):
            yield from _walk_nodes(child, path + (index,))


def _element_values(element: Element, params: Dict[str, float]) -> List[float]:
    return [float(params[spec.name]) for spec in element.params]


def characteristic_times(circuit: CircuitNode, params: Dict[str, float]) -> Tuple[Tuple[str, float], ...]:
    """从拓扑和参数提取支路特征时间 τ（用于重复/频段外诊断）。

    * `R∥C` 支路：τ = R·C；
    * `R∥Q` 支路：τ = (R·Q)^(1/α)；
    * 出现 `Ws`/`Wo` 时直接取其 τ_D 参数。
    多个并联 R 时用其并联等效电阻；没有并联 R 的孤立 C/Q 不产生 τ。
    """
    found: List[Tuple[str, float]] = []
    seen_diffusion = set()
    for _path, node in _walk_nodes(circuit):
        if isinstance(node, Parallel):
            r_children = [child for child in node.children
                          if isinstance(child, Element) and child.kind == "R"]
            r_equivalent: Optional[float] = None
            if r_children:
                try:
                    conductances = [1.0 / _element_values(child, params)[0]
                                    for child in r_children]
                    if all(math.isfinite(g) and g > 0 for g in conductances):
                        r_equivalent = 1.0 / sum(conductances)
                except (KeyError, ZeroDivisionError, TypeError, ValueError):
                    r_equivalent = None
            if r_equivalent is None or not math.isfinite(r_equivalent) or r_equivalent <= 0:
                continue
            for child in node.children:
                if not isinstance(child, Element) or child.kind not in ("C", "Q"):
                    continue
                try:
                    values = _element_values(child, params)
                    if child.kind == "C":
                        tau = r_equivalent * values[0]
                    else:
                        q_value, alpha = values[0], values[1]
                        if not (math.isfinite(alpha) and alpha > 0):
                            continue
                        tau = (r_equivalent * q_value) ** (1.0 / alpha)
                except (KeyError, OverflowError, TypeError, ValueError):
                    continue
                if math.isfinite(tau) and tau > 0:
                    found.append((child.tag, float(tau)))
    for _path, node in _walk_nodes(circuit):
        if isinstance(node, Element) and node.kind in ("Ws", "Wo"):
            try:
                tau = _element_values(node, params)[1]
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            if node.tag not in seen_diffusion and math.isfinite(tau) and tau > 0:
                found.append((node.tag, float(tau)))
                seen_diffusion.add(node.tag)
    return tuple(found)


def diagnose_fit(result: CircuitFitResult,
                 circuit: Optional[CircuitNode] = None) -> Tuple[str, ...]:
    """基于已拟合结果做可解释诊断，返回机器可读的 flag 元组（不修改结果）。

    flags: not_converged / near_boundary / stderr_unavailable / high_stderr /
    high_relative_error（相对 |Z| 的 RMSE >10%）/ high_correlation（|corr|>0.98）/
    residual_structure（相邻频率归一化残差 lag-1 自相关绝对值 > max(0.5, 2.5/√N)）/
    low_frequency_tail_misfit（最低 20% 频率点的相对残差 RMS >3%）/
    duplicate_tau（两支路 τ 比 <2）/ tau_outside_band（超出频段两端 10 倍之外，提示外推）。
    """
    flags: List[str] = []

    def add(flag: str) -> None:
        if flag not in flags:
            flags.append(flag)

    if not result.success:
        add("not_converged")
    specs = result.model.params
    boundary = False
    high_stderr = False
    stderr_missing = False
    for spec in specs:
        value = float(result.params.get(spec.name, float("nan")))
        error = float(result.stderr.get(spec.name, float("nan")))
        if not math.isfinite(value):
            add("invalid_parameter")
            continue
        if spec.log_scale:
            near = value <= spec.lower * 1.001 or value >= spec.upper * 0.999
        else:
            width = spec.upper - spec.lower
            near = ((value - spec.lower) <= width * 0.001
                    or (spec.upper - value) <= width * 0.001)
        boundary = boundary or near
        if not math.isfinite(error):
            stderr_missing = True
        elif value != 0 and error / abs(value) > 0.5:
            high_stderr = True
    if boundary:
        add("near_boundary")
    if stderr_missing:
        add("stderr_unavailable")
    if high_stderr:
        add("high_stderr")
    if math.isfinite(result.rmse_rel) and result.rmse_rel > 0.10:
        add("high_relative_error")

    covariance = getattr(result, "covariance", None)
    if covariance is not None:
        covariance_array = np.asarray(covariance, dtype=float)
        if covariance_array.shape == (len(specs), len(specs)):
            diagonal = np.diag(covariance_array)
            if np.all(np.isfinite(diagonal)) and np.all(diagonal > 0):
                correlation = covariance_array / np.sqrt(np.outer(diagonal, diagonal))
                if np.all(np.isfinite(correlation)):
                    np.fill_diagonal(correlation, 0.0)
                    if float(np.max(np.abs(correlation))) > 0.98:
                        add("high_correlation")

    residual = np.asarray(result.residuals, dtype=complex)
    z_exp = np.asarray(result.z_exp, dtype=complex)
    if residual.size == z_exp.size and residual.size >= 4:
        relative = residual / np.maximum(np.abs(z_exp), 1e-30)
        rms = float(np.sqrt(np.mean(np.abs(relative) ** 2)))
        if math.isfinite(rms) and rms > 1e-8:
            order = np.argsort(result.freq)
            threshold = max(0.5, 2.5 / math.sqrt(float(residual.size)))
            for component in (relative.real[order], relative.imag[order]):
                if np.std(component) <= 0.0:
                    continue
                rho = float(np.corrcoef(component[:-1], component[1:])[0, 1])
                if math.isfinite(rho) and abs(rho) >= threshold:
                    add("residual_structure")
                    break
    if residual.size == z_exp.size and residual.size >= 5:
        order = np.argsort(result.freq)
        relative_magnitude = (np.abs(residual[order])
                              / np.maximum(np.abs(z_exp[order]), 1e-30))
        tail_count = max(5, residual.size // 5)      # 最低频 20% 点
        tail_rms = float(np.sqrt(np.mean(relative_magnitude[:tail_count] ** 2)))
        if math.isfinite(tail_rms) and tail_rms > 0.03:
            add("low_frequency_tail_misfit")

    if circuit is not None:
        try:
            taus = characteristic_times(circuit, result.params)
        except (KeyError, ValueError, TypeError, ZeroDivisionError):
            taus = ()
        taus = [tau for _label, tau in taus
                if math.isfinite(tau) and tau > 0]
        if len(taus) >= 2:
            ordered = sorted(taus)
            if any(high / low < 2.0 for low, high in zip(ordered, ordered[1:])):
                add("duplicate_tau")
        if taus:
            f_min = float(np.min(result.freq))
            f_max = float(np.max(result.freq))
            tau_fast = 1.0 / (2.0 * np.pi * max(f_max, 1e-30))
            tau_slow = 1.0 / (2.0 * np.pi * max(f_min, 1e-30))
            if any(tau < tau_fast / 10.0 or tau > tau_slow * 10.0 for tau in taus):
                add("tau_outside_band")
    return tuple(flags)


# ------------------------------------------------------------------ 候选库与邻域
def default_seed_circuits() -> Tuple[CircuitNode, ...]:
    """15 个种子电路（覆盖当前四模型 + L / 有限扩散 / 混合 RC-RQ / 多支路）。"""
    return (
        series(R("Rs"), parallel(R("Rct"), C("Cdl"))),                           # R(RC)
        series(R("Rs"), parallel(R("Rct"), Q("Q1"))),                            # R(RQ)
        series(R("Rs"), parallel(R("R1"), Q("Q1")), parallel(R("R2"), Q("Q2"))),  # 2×R(RQ)
        series(R("Rs"), parallel(R("Rct"), Q("Q1")), W("W1")),                    # R(RQ)W
        series(R("Rs"), parallel(R("Rct"), C("Cdl")), W("W1")),                   # R(RC)W
        series(R("Rs"), parallel(R("R1"), C("C1")), parallel(R("R2"), C("C2"))),  # 2×R(RC)
        series(R("Rs"), parallel(R("R1"), C("C1")), parallel(R("R2"), Q("Q2"))),  # RC+RQ
        series(L("L0"), R("Rs"), parallel(R("Rct"), Q("Q1"))),                    # L+R(RQ)
        series(L("L0"), R("Rs"), parallel(R("Rct"), C("Cdl"))),                   # L+R(RC)
        series(R("Rs"), parallel(R("Rct"), Q("Q1")), Ws("D1")),                   # R(RQ)+Ws
        series(R("Rs"), parallel(R("Rct"), Q("Q1")), Wo("D1")),                   # R(RQ)+Wo
        series(R("Rs"), parallel(R("Rct"), C("Cdl")), Ws("D1")),                  # R(RC)+Ws
        series(R("Rs"), parallel(R("Rct"), C("Cdl")), Wo("D1")),                  # R(RC)+Wo
        series(R("Rs"), parallel(R("R1"), Q("Q1")), parallel(R("R2"), Q("Q2")), W("W1")),
        series(R("Rs"), parallel(R("R1"), C("C1")), parallel(R("R2"), C("C2")), W("W1")),
    )


def _count_elements(circuit: CircuitNode) -> int:
    if isinstance(circuit, Element):
        return 1
    return sum(_count_elements(child) for child in circuit.children)


def _replace_subtree(node: CircuitNode, path: Tuple[int, ...],
                     replacement: CircuitNode) -> CircuitNode:
    if not path:
        return replacement
    if isinstance(node, Element):
        raise ValueError("非法路径：Element 没有子节点")
    index = path[0]
    children = list(node.children)
    children[index] = _replace_subtree(children[index], path[1:], replacement)
    return type(node)(*children)


def _fresh_element(used_names: set, factory, prefix: str) -> Element:
    """在 used_names 之外按 prefix1, prefix2... 找可用 tag 并建元件。"""
    for index in range(1, 10000):
        tag = f"{prefix}{index}"
        try:
            element = factory(tag)
        except ValueError:
            continue
        if all(spec.name not in used_names for spec in element.params):
            return element
    raise RuntimeError(f"无法为 {prefix} 分配唯一参数名")


def neighbor_circuits(circuit: CircuitNode, *, max_elements: int = 6,
                      max_parameters: int = 10) -> List[Tuple[str, CircuitNode]]:
    """对候选做一次确定性的“加一个元件/换元件”邻域扩展。

    返回 [(origin_label, new_circuit)]，已按 structure 去重并筛掉超过
    max_elements / max_parameters 的候选。不在此处拟合。
    """
    used = {spec.name for spec in circuit.params}
    raw: List[Tuple[str, CircuitNode]] = []

    def allow(node: CircuitNode) -> bool:
        return (_count_elements(node) <= max_elements
                and len(node.params) <= max_parameters)

    def add(origin: str, node: CircuitNode) -> None:
        if allow(node):
            raw.append((origin, node))

    # 1) 顶层串联追加单个元件
    for label, factory, prefix in (("add_L_series", L, "L"),
                                    ("add_Q_series", Q, "Q"),
                                    ("add_C_series", C, "C"),
                                    ("add_W_series", W, "W"),
                                    ("add_Ws_series", Ws, "D"),
                                    ("add_Wo_series", Wo, "D")):
        add(label, series(circuit, _fresh_element(used, factory, prefix)))

    # 2) 顶层串联追加一条新的并联支路
    for label, factory, prefix in (("add_RQ_branch", Q, "Q"),
                                    ("add_RC_branch", C, "C")):
        local_used = set(used)
        resistor = _fresh_element(local_used, R, "R")
        local_used.update(spec.name for spec in resistor.params)
        reactive = _fresh_element(local_used, factory, prefix)
        add(label, series(circuit, parallel(resistor, reactive)))

    # 3) 元件替换（C↔Q、W↔Ws/Wo、Ws↔Wo）与支路内串联扩散元件
    for path, node in _walk_nodes(circuit):
        if isinstance(node, Element):
            replacements: List[Tuple[str, Element]] = []
            remaining = used - {spec.name for spec in node.params}
            if node.kind == "C":
                replacements.append(("c_to_q", _fresh_element(remaining, Q, "Q")))
            elif node.kind == "Q":
                replacements.append(("q_to_c", _fresh_element(remaining, C, "C")))
            elif node.kind == "W":
                replacements.extend((
                    ("w_to_ws", _fresh_element(remaining, Ws, "D")),
                    ("w_to_wo", _fresh_element(remaining, Wo, "D")),
                ))
            elif node.kind == "Ws":
                replacements.extend((
                    ("ws_to_w", _fresh_element(remaining, W, "W")),
                    ("ws_to_wo", _fresh_element(remaining, Wo, "D")),
                ))
            elif node.kind == "Wo":
                replacements.extend((
                    ("wo_to_w", _fresh_element(remaining, W, "W")),
                    ("wo_to_ws", _fresh_element(remaining, Ws, "D")),
                ))
            for label, new_element in replacements:
                try:
                    add(label, _replace_subtree(circuit, path, new_element))
                except ValueError:
                    continue
        elif isinstance(node, Parallel):
            for label, factory, prefix in (("branch_add_W", W, "W"),
                                            ("branch_add_Ws", Ws, "D"),
                                            ("branch_add_Wo", Wo, "D")):
                try:
                    new_branch = series(node, _fresh_element(used, factory, prefix))
                    add(label, _replace_subtree(circuit, path, new_branch))
                except ValueError:
                    continue

    seen = set()
    result: List[Tuple[str, CircuitNode]] = []
    for origin, node in raw:
        key = node.structure
        if key not in seen:
            seen.add(key)
            result.append((origin, node))
    return result


# ------------------------------------------------------------------ 搜索
def _clean_search_inputs(freq, z):
    freq_arr = np.asarray(freq, dtype=float).ravel()
    z_arr = np.asarray(z, dtype=complex).ravel()
    if freq_arr.shape != z_arr.shape:
        raise ValueError("freq 与 z 长度不一致")
    mask = (np.isfinite(freq_arr) & (freq_arr > 0)
            & np.isfinite(np.real(z_arr)) & np.isfinite(np.imag(z_arr)))
    freq_arr = freq_arr[mask]
    z_arr = z_arr[mask]
    if freq_arr.size < 3:
        raise ValueError(f"有效频点不足（{freq_arr.size} 个），至少需要 3 个点")
    return freq_arr, z_arr


def _candidate_order(candidate: CircuitCandidate):
    return (not candidate.feasible,
            candidate.bic if math.isfinite(candidate.bic) else _INF,
            candidate.n_params, candidate.n_elements, candidate.canonical)


def _evaluate_candidate(circuit: CircuitNode, origin: str, freq: np.ndarray,
                        z: np.ndarray, config: CircuitSearchConfig,
                        tau_hints: Tuple[float, ...], max_starts: int,
                        initial_params=None) -> CircuitCandidate:
    n_elements = _count_elements(circuit)
    n_params = len(circuit.params)
    try:
        result = fit_network(
            freq, z, circuit, weighting=config.weighting, loss=config.loss,
            max_nfev=config.max_nfev, initial_params=initial_params,
            tau_hints=tau_hints, max_starts=max_starts,
        )
    except Exception as exc:               # noqa: BLE001 - 单个候选失败不中止整次搜索
        return CircuitCandidate(
            circuit=circuit, origin=origin, n_elements=n_elements,
            n_params=n_params, error=f"{type(exc).__name__}: {exc}",
        )
    bic, aicc = information_criteria(result)
    flags = diagnose_fit(result, circuit)
    feasible = bool(result.success and math.isfinite(bic) and math.isfinite(aicc))
    return CircuitCandidate(
        circuit=circuit, origin=origin, n_elements=n_elements,
        n_params=n_params, result=result, bic=bic, aicc=aicc,
        feasible=feasible, flags=flags,
    )


def drt_tau_hints(freq, z, *, max_count: int = 3,
                  relative_cutoff: float = 0.1) -> Tuple[float, ...]:
    """可选的 DRT 峰 τ 提示：对默认 DRT 反演的 γ 做局部峰提取。

    这是额外提示，不保证成功：DRT 反演失败/没有有效峰时返回空元组并 debug 记录；
    搜索本身不依赖 DRT。设置 ``CircuitSearchConfig(use_drt_hints=True)`` 或手动把
    此函数的返回值传给 ``search_circuits(..., tau_hints=...)``。
    """
    try:
        from core.config import DRTConfig
        from core.inversion import invert
        drt = invert(np.asarray(freq, dtype=float), np.asarray(z, dtype=complex), DRTConfig())
    except Exception as exc:               # noqa: BLE001 - 没有 DRT 提示仍可继续搜索
        _LOGGER.debug("DRT tau hints unavailable: %s", exc)
        return ()
    gamma = np.asarray(drt.gamma, dtype=float)
    tau = np.asarray(drt.tau, dtype=float)
    if gamma.size != tau.size or gamma.size < 3:
        return ()
    maximum = float(np.max(gamma))
    if not math.isfinite(maximum) or maximum <= 0:
        return ()
    peaks = []
    for index in range(1, gamma.size - 1):
        if (gamma[index] > 0 and gamma[index] >= gamma[index - 1]
                and gamma[index] > gamma[index + 1]):
            peaks.append((float(gamma[index]), float(tau[index])))
    peaks.sort(key=lambda item: item[0], reverse=True)
    threshold = float(relative_cutoff) * maximum
    hints = []
    for amplitude, tau_value in peaks:
        if amplitude < threshold:
            continue
        if math.isfinite(tau_value) and tau_value > 0:
            hints.append(float(tau_value))
        if len(hints) >= max(1, int(max_count)):
            break
    return tuple(hints)


def search_circuits(freq, z, *, config: Optional[CircuitSearchConfig] = None,
                    seed_circuits: Optional[Sequence[CircuitNode]] = None,
                    tau_hints: Sequence[float] = (),
                    use_drt_hints: Optional[bool] = None,
                    cancel_check: Optional[Callable[[], bool]] = None) -> CircuitSearchResult:
    """自动评估候选电路：种子库 → 邻域束搜索 → 精修 → BIC/AICc 排名。

    参数
    ----
    freq, z : EIS 谱（Hz 与 Z' + jZ''）。
    config : `CircuitSearchConfig`；None 用默认预算。
    seed_circuits : 覆盖默认 15 个种子；用于测试或用户从特定物理模型出发。
    tau_hints : 手动提供的时间常数提示（s），传给 `fit_network`。
    use_drt_hints : 是否额外从默认 DRT 反演提取 τ 提示；None 用 config.use_drt_hints。
    cancel_check : 可选的无参回调；返回 True 时在下一个候选/精修前协作式停止，
                   返回已完成排序的候选并把 `stop_reason="cancelled"`（不丢弃已有结果）。

    返回 `CircuitSearchResult`：candidates 已按（可行优先，BIC 升序，复杂度，canonical）排序，
    `best` 为第一个 feasible 候选。每轮的父候选为当前 BIC 前 `beam_width` 个可行者；
    最多 `max_rounds` 轮，最多评估 `max_evaluated` 个不同 structure 的候选（不含精修）。
    """
    if config is None:
        config = CircuitSearchConfig()
    if not isinstance(config, CircuitSearchConfig):
        raise TypeError("config 必须是 CircuitSearchConfig")
    freq_arr, z_arr = _clean_search_inputs(freq, z)
    n_valid = int(freq_arr.size)
    hints = [float(value) for value in (tau_hints or ())
             if isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) > 0]
    want_drt = config.use_drt_hints if use_drt_hints is None else bool(use_drt_hints)
    if want_drt:
        for hint in drt_tau_hints(freq_arr, z_arr):
            if not any(math.isclose(hint, old, rel_tol=1e-6) for old in hints):
                hints.append(hint)
    hint_tuple = tuple(hints)

    seeds = list(default_seed_circuits() if seed_circuits is None else seed_circuits)
    for seed in seeds:
        if not isinstance(seed, (Element, Series, Parallel)):
            raise TypeError("seed_circuits 的元素必须是 DSL 的 Element/Series/Parallel")
    candidates: List[CircuitCandidate] = []
    by_structure: Dict[str, CircuitCandidate] = {}
    n_evaluated = 0

    def allowed(circuit: CircuitNode) -> bool:
        return (len(circuit.params) <= config.max_parameters
                and _count_elements(circuit) <= config.max_elements
                and 2 * n_valid - len(circuit.params) >= config.min_dof)

    def try_candidate(circuit: CircuitNode, origin: str) -> Optional[CircuitCandidate]:
        nonlocal n_evaluated
        key = circuit.structure
        if key in by_structure or not allowed(circuit):
            return None
        if n_evaluated >= config.max_evaluated:
            return None
        n_evaluated += 1
        candidate = _evaluate_candidate(
            circuit, origin, freq_arr, z_arr, config, hint_tuple,
            max_starts=config.screen_starts,
        )
        by_structure[key] = candidate
        candidates.append(candidate)
        return candidate

    stop_reason = "completed"
    rounds_completed = 0
    was_cancelled = False

    def is_cancelled() -> bool:
        return bool(cancel_check is not None and cancel_check())

    for seed in seeds:
        if is_cancelled():
            was_cancelled = True
            stop_reason = "cancelled"
            break
        if n_evaluated >= config.max_evaluated:
            break
        try_candidate(seed, "seed")

    if not was_cancelled:
        for round_index in range(config.max_rounds):
            if is_cancelled():
                was_cancelled = True
                stop_reason = "cancelled"
                break
            ranked = sorted(candidates, key=_candidate_order)
            parents = [candidate for candidate in ranked if candidate.feasible][:config.beam_width]
            if not parents:
                stop_reason = "no_feasible_parent"
                break
            before = len(candidates)
            for parent in parents:
                if is_cancelled():
                    was_cancelled = True
                    break
                if n_evaluated >= config.max_evaluated:
                    break
                for operation, neighbor in neighbor_circuits(
                        parent.circuit, max_elements=config.max_elements,
                        max_parameters=config.max_parameters):
                    if is_cancelled():
                        was_cancelled = True
                        break
                    if n_evaluated >= config.max_evaluated:
                        break
                    try_candidate(neighbor, f"r{round_index + 1}:{operation}")
                if was_cancelled:
                    break
            if was_cancelled:
                stop_reason = "cancelled"
                break
            rounds_completed = round_index + 1
            if n_evaluated >= config.max_evaluated:
                stop_reason = "max_evaluated"
                break
            if len(candidates) == before:
                stop_reason = "no_new_candidates"
                break

    n_refined = 0
    if not was_cancelled:
        ranked = sorted(candidates, key=_candidate_order)
        for candidate in ranked[:config.finalists]:
            if is_cancelled():
                was_cancelled = True
                stop_reason = "cancelled"
                break
            if candidate.result is None:
                continue
            refined = _evaluate_candidate(
                candidate.circuit, candidate.origin, freq_arr, z_arr, config,
                hint_tuple, max_starts=config.refine_starts,
                initial_params=candidate.result.params,
            )
            if refined.result is None:
                continue
            if (refined.result.chi2
                    <= candidate.result.chi2 + 1e-12 * max(1.0, candidate.result.chi2)):
                candidate.result = refined.result
                candidate.bic = refined.bic
                candidate.aicc = refined.aicc
                candidate.feasible = refined.feasible
                candidate.flags = refined.flags
                candidate.error = refined.error
                candidate.refined = True
                n_refined += 1

    feasible_bics = [candidate.bic for candidate in candidates
                     if candidate.feasible and math.isfinite(candidate.bic)]
    best_bic = min(feasible_bics) if feasible_bics else _INF
    for candidate in candidates:
        candidate.delta_bic = (
            candidate.bic - best_bic
            if math.isfinite(candidate.bic) and math.isfinite(best_bic)
            else _INF
        )
    candidates.sort(key=_candidate_order)
    if not candidates and stop_reason != "cancelled":
        stop_reason = "no_candidates"
    return CircuitSearchResult(
        candidates=candidates,
        config=config,
        tau_hints=hint_tuple,
        n_evaluated=n_evaluated,
        n_refined=n_refined,
        rounds_completed=rounds_completed,
        stop_reason=stop_reason,
    )


def export_search_candidates(result: CircuitSearchResult, path) -> str:
    """把候选排名导出为 CSV（供审阅/归档；未入库的结果也可保存）。"""
    import pandas as pd

    rows = []
    for rank, candidate in enumerate(result.candidates, start=1):
        fit = candidate.result
        rows.append({
            "Rank": rank,
            "Circuit": candidate.formula,
            "Structure": candidate.structure,
            "BIC": candidate.bic if math.isfinite(candidate.bic) else float("nan"),
            "AICc": candidate.aicc if math.isfinite(candidate.aicc) else float("nan"),
            "Delta_BIC": (candidate.delta_bic if math.isfinite(candidate.delta_bic)
                          else float("nan")),
            "R2": fit.r2 if fit is not None else float("nan"),
            "RMSE_rel": fit.rmse_rel if fit is not None else float("nan"),
            "N_params": candidate.n_params,
            "N_elements": candidate.n_elements,
            "Feasible": bool(candidate.feasible),
            "Flags": "|".join(candidate.flags),
            "Origin": candidate.origin,
            "Refined": bool(candidate.refined),
            "Parameters": (json.dumps(fit.params, ensure_ascii=False)
                           if fit is not None else ""),
            "Error": candidate.error,
        })
    frame = pd.DataFrame(rows, columns=[
        "Rank", "Circuit", "Structure", "BIC", "AICc", "Delta_BIC", "R2",
        "RMSE_rel", "N_params", "N_elements", "Feasible", "Flags", "Origin",
        "Refined", "Parameters", "Error",
    ])
    frame.to_csv(str(path), index=False, float_format="%.10g")
    return str(path)
