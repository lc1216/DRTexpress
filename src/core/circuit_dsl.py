# src/core/circuit_dsl.py
"""EIS 等效电路的电路 DSL（元件 / 串并联 / 规范化 / 复阻抗求值）。

设计目标
--------
* **可组合**：任意电路都由 Element、Series、Parallel 三种节点组成；
  Series 的阻抗相加，Parallel 的导纳相加（Z = 1 / Σ(1/Z_i)）。
* **可去重**：``series()`` / ``parallel()`` 会展开同类型嵌套并按 canonical 字符串
  排序，因此交换结合律等价的写法得到完全相同的对象/字符串；``structure`` 进一步
  忽略参数名，只折迭拓扑结构（留给后续自动搜索去重）。
* **可拟合**：每个节点通过 ``params`` 暴露 ParamSpec 元组，``evaluate(values, freq)``
  按该顺序接受参数并返回复阻抗（freq 单位 Hz，容性阻抗虚部为负）。
* **无 Qt 依赖**：本模块与 ``core.circuit_fit`` 的优化器分离，可独立测试与复用。

元件阻抗（ω = 2πf）
------------------
===========  =============================================  ===========
kind          Z(ω)                                           参数
===========  =============================================  ===========
``R``         R                                              R
``C``         1 / (jωC)                                     C
``L``         jωL                                           L
``Q`` (CPE)   1 / (Q (jω)^α)                                Q, alpha
``W``         σw / sqrt(jω)                                 W 系数
``Ws``        Rw tanh(sqrt(jωτ)) / sqrt(jωτ)                Rw, tau
``Wo``        Rw coth(sqrt(jωτ)) / sqrt(jωτ)                Rw, tau
===========  =============================================  ===========

其中 ``Ws`` 是有限长度（透射端）Warburg，``Wo`` 是有限空间/阻塞端 Warburg。
所有参数都有物理上下界（见各工厂函数），正值参数用 log10 变换。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "ParamSpec", "Element", "Series", "Parallel", "CircuitNode",
    "R", "C", "L", "Q", "W", "Ws", "Wo", "series", "parallel",
]

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class ParamSpec:
    """一个拟合参数的定义与物理边界。"""

    name: str
    unit: str
    lower: float
    upper: float
    log_scale: bool = True
    description: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not _IDENTIFIER.match(self.name):
            raise ValueError(f"参数名必须是合法标识符: {self.name!r}")
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)
                and self.upper > self.lower):
            raise ValueError(f"参数 {self.name} 的边界无效: [{self.lower}, {self.upper}]")
        if self.log_scale and self.lower <= 0:
            raise ValueError(f"log 参数 {self.name} 的下界必须为正: {self.lower}")


def _check_identifier(value: str, what: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.match(value):
        raise ValueError(f"{what}必须是合法标识符（字母/数字/下划线，不能以数字开头）: {value!r}")
    return value


def _check_param_count(kind: str, params: Sequence[ParamSpec]) -> None:
    expected = _PARAM_COUNTS[kind]
    if len(params) != expected:
        raise ValueError(f"元件 {kind} 需要 {expected} 个参数，收到 {len(params)} 个")


_PARAM_COUNTS: Dict[str, int] = {
    "R": 1, "C": 1, "L": 1, "Q": 2, "W": 1, "Ws": 2, "Wo": 2,
}


@dataclass(frozen=True)
class Element:
    """一个电路元件实例。

    ``tag`` 用于显示（如 ``Rs``、``Q1``），``params`` 是全局唯一的参数定义
    （由 R()/C()/L()/Q()/W()/Ws()/Wo() 工厂生成）。``kind`` 决定求值公式。
    """

    kind: str
    tag: str
    params: Tuple[ParamSpec, ...]

    def __post_init__(self):
        if self.kind not in _PARAM_COUNTS:
            raise ValueError(f"未知元件类型: {self.kind!r}")
        _check_identifier(self.tag, "元件名")
        _check_param_count(self.kind, self.params)
        seen = set()
        for spec in self.params:
            if spec.name in seen:
                raise ValueError(f"元件 {self.tag} 内部参数名重复: {spec.name}")
            seen.add(spec.name)

    @property
    def canonical(self) -> str:
        return f"{self.kind}({','.join(spec.name for spec in self.params)})"

    @property
    def structure(self) -> str:
        # 参数名不参与拓扑结构；只比较元件种类。
        return self.kind

    @property
    def formula(self) -> str:
        if self.kind in ("R", "C", "L"):
            return self.tag
        return f"{self.kind}({self.tag})"

    def _evaluate_omega(self, values: Sequence[float], omega: np.ndarray) -> np.ndarray:
        _check_param_count(self.kind, self.params)
        if len(values) != len(self.params):
            raise ValueError(
                f"元件 {self.tag} 需要 {len(self.params)} 个参数，收到 {len(values)} 个")
        omega = np.asarray(omega, dtype=float)
        if self.kind == "R":
            return np.full(omega.shape, float(values[0]), dtype=complex)
        if self.kind == "C":
            return 1.0 / (1j * omega * float(values[0]))
        if self.kind == "L":
            return 1j * omega * float(values[0])
        if self.kind == "Q":
            q_value, alpha = float(values[0]), float(values[1])
            return 1.0 / (q_value * np.power(1j * omega, alpha))
        if self.kind == "W":
            return float(values[0]) / np.sqrt(1j * omega)
        if self.kind in ("Ws", "Wo"):
            r_value, tau = float(values[0]), float(values[1])
            root = np.sqrt(1j * omega * tau)
            if self.kind == "Ws":
                return r_value * np.tanh(root) / root
            return r_value / (np.tanh(root) * root)
        raise ValueError(f"未知元件类型: {self.kind!r}")

    def evaluate(self, values: Sequence[float], freq) -> np.ndarray:
        frequencies = _check_frequencies(freq)
        return self._evaluate_omega(values, 2.0 * np.pi * frequencies)


class _Composed:
    """Series / Parallel 的公共部分（children、参数展开、求值入口）。"""

    children: Tuple["CircuitNode", ...]

    @property
    def params(self) -> Tuple[ParamSpec, ...]:
        return tuple(spec for child in self.children for spec in child.params)

    def evaluate(self, values: Sequence[float], freq) -> np.ndarray:
        frequencies = _check_frequencies(freq)
        return self._evaluate_omega(values, 2.0 * np.pi * frequencies)

    def _values_for(self, values: Sequence[float], index: int) -> Tuple[float, ...]:
        start = 0
        for child in self.children[:index]:
            start += len(child.params)
        count = len(self.children[index].params)
        if len(values) != len(self.params):
            raise ValueError(
                f"电路需要 {len(self.params)} 个参数，收到 {len(values)} 个")
        return tuple(float(v) for v in values[start:start + count])

    def __eq__(self, other) -> bool:
        return type(self) is type(other) and self.children == other.children

    def __hash__(self) -> int:
        return hash((type(self), self.children))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(map(repr, self.children))})"


def _flatten_children(children: Iterable["CircuitNode"], cls) -> List["CircuitNode"]:
    flat: List[CircuitNode] = []
    for child in children:
        if not isinstance(child, (Element, Series, Parallel)):
            raise TypeError(f"电路节点必须是 Element/Series/Parallel，收到 {type(child).__name__}")
        if isinstance(child, cls):
            flat.extend(child.children)
        else:
            flat.append(child)
    if not flat:
        raise ValueError("Series/Parallel 至少需要一个子电路")
    names: List[str] = []
    for child in flat:
        names.extend(spec.name for spec in child.params)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"电路中参数名必须唯一，重复: {', '.join(duplicates)}")
    return flat


def _order_key(node: "CircuitNode"):
    return (node.structure, node.canonical)


class Series(_Composed):
    """串联：Z = Σ Z_i。子节点按 canonical 排序以保证等价写法相同。"""

    __slots__ = ("children",)

    def __init__(self, *children):
        flat = _flatten_children(children, Series)
        if len(flat) < 2:
            raise ValueError("Series 至少需要两个子电路；单个子电路请直接使用它")
        self.children = tuple(sorted(flat, key=_order_key))

    @property
    def canonical(self) -> str:
        return "S(" + ",".join(child.canonical for child in self.children) + ")"

    @property
    def structure(self) -> str:
        return "S(" + "|".join(sorted(child.structure for child in self.children)) + ")"

    @property
    def formula(self) -> str:
        parts = []
        for child in self.children:
            text = child.formula
            parts.append(f"({text})" if isinstance(child, Parallel) else text)
        return " + ".join(parts)

    def _evaluate_omega(self, values: Sequence[float], omega: np.ndarray) -> np.ndarray:
        total = np.zeros(np.asarray(omega).shape, dtype=complex)
        for index, child in enumerate(self.children):
            total = total + child._evaluate_omega(
                self._values_for(values, index), omega)
        return total


class Parallel(_Composed):
    """并联：Z = 1 / Σ(1/Z_i)。"""

    __slots__ = ("children",)

    def __init__(self, *children):
        flat = _flatten_children(children, Parallel)
        if len(flat) < 2:
            raise ValueError("Parallel 至少需要两个子电路；单个子电路请直接使用它")
        self.children = tuple(sorted(flat, key=_order_key))

    @property
    def canonical(self) -> str:
        return "P(" + ",".join(child.canonical for child in self.children) + ")"

    @property
    def structure(self) -> str:
        return "P(" + "|".join(sorted(child.structure for child in self.children)) + ")"

    @property
    def formula(self) -> str:
        parts = []
        for child in self.children:
            text = child.formula
            parts.append(f"({text})" if isinstance(child, Series) else text)
        return " ∥ ".join(parts)

    def _evaluate_omega(self, values: Sequence[float], omega: np.ndarray) -> np.ndarray:
        admittance = np.zeros(np.asarray(omega).shape, dtype=complex)
        for index, child in enumerate(self.children):
            z_child = child._evaluate_omega(self._values_for(values, index), omega)
            admittance = admittance + 1.0 / z_child
        return 1.0 / admittance


CircuitNode = Union[Element, Series, Parallel]


def _check_frequencies(freq) -> np.ndarray:
    frequencies = np.asarray(freq, dtype=float)
    if frequencies.ndim == 0:
        frequencies = frequencies.reshape(1)
    if not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0):
        raise ValueError("频率必须是有限正数（单位 Hz）")
    return frequencies


def series(*children: CircuitNode) -> CircuitNode:
    """构造规范化的串联节点；只有一项时返回该子节点本身。"""
    flat = _flatten_children(children, Series)
    if len(flat) == 1:
        return flat[0]
    return Series(*flat)


def parallel(*children: CircuitNode) -> CircuitNode:
    """构造规范化的并联节点；只有一项时返回该子节点本身。"""
    flat = _flatten_children(children, Parallel)
    if len(flat) == 1:
        return flat[0]
    return Parallel(*flat)


# ------------------------------------------------------------------ 元件工厂
def R(name: str) -> Element:
    """电阻 R（Ω）。参数名即 name。"""
    _check_identifier(name, "电阻名")
    return Element("R", name, (
        ParamSpec(name, "Ω", 1e-6, 1e7, True, "电阻"),
    ))


def C(name: str) -> Element:
    """理想电容 C（F）。参数名即 name。"""
    _check_identifier(name, "电容名")
    return Element("C", name, (
        ParamSpec(name, "F", 1e-15, 1e3, True, "理想电容"),
    ))


def L(name: str) -> Element:
    """电感 L（H）。参数名即 name。"""
    _check_identifier(name, "电感名")
    return Element("L", name, (
        ParamSpec(name, "H", 1e-15, 1e3, True, "电感"),
    ))


def Q(name: str, alpha_name: str = None) -> Element:
    """常相位角元件 CPE：Z = 1 / (Q (jω)^α)。

    ``name`` 是 CPE 系数 Q 的参数名（例如 ``Q1``）；alpha 的默认参数名由
    ``Q1`` 推出 ``alpha1``（其它名字用 ``alpha_<name>``），也可以显式指定
    ``alpha_name``。单位 F·s^(α-1)。
    """
    _check_identifier(name, "CPE 系数名")
    if alpha_name is None:
        if name.startswith("Q") and name[1:].isdigit():
            alpha_name = "alpha" + name[1:]
        else:
            alpha_name = "alpha_" + name
    _check_identifier(alpha_name, "CPE 指数名")
    if alpha_name == name:
        raise ValueError("CPE 系数名与指数名不能相同")
    return Element("Q", name, (
        ParamSpec(name, "F·s^(α-1)", 1e-15, 1e3, True, "CPE 系数 Q"),
        ParamSpec(alpha_name, "-", 0.1, 1.0, False, "CPE 指数 α（1 = 理想电容）"),
    ))


def W(name: str) -> Element:
    """半无限 Warburg：Z = σw / sqrt(jω)，σw 单位 Ω·s^(-1/2)。

    ``name`` 是元件标签（如 ``W1``），参数默认叫 ``sigma_w1``；不是 W 开头加数字
    的标签用 ``sigma_<name>``。
    """
    _check_identifier(name, "Warburg 名")
    if name.startswith("W") and name[1:].isdigit():
        sigma_name = "sigma_w" + name[1:]
    else:
        sigma_name = "sigma_" + name
    return Element("W", name, (
        ParamSpec(sigma_name, "Ω·s^(-1/2)", 1e-8, 1e7, True, "Warburg 系数 σw"),
    ))


def _finite_diffusion(name: str, kind: str) -> Element:
    _check_identifier(name, "扩散元件名")
    r_name = "R_" + name
    tau_name = "tau_" + name
    if kind == "Ws":
        description = "有限长度（透射端）Warburg 系数 Rw"
    else:
        description = "有限空间（阻塞端）Warburg 系数 Rw"
    return Element(kind, name, (
        ParamSpec(r_name, "Ω", 1e-6, 1e7, True, description),
        ParamSpec(tau_name, "s", 1e-9, 1e6, True, "扩散时间常数 τ_D"),
    ))


def Ws(name: str) -> Element:
    """有限长度（透射端）Warburg：Z = Rw·tanh(√(jωτ))/√(jωτ)。"""
    return _finite_diffusion(name, "Ws")


def Wo(name: str) -> Element:
    """有限空间（阻塞端）Warburg：Z = Rw·coth(√(jωτ))/√(jωτ)。"""
    return _finite_diffusion(name, "Wo")
