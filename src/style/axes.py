# style/axes.py
"""坐标轴显示范围：手动设 X/Y 的上下限（可对对数轴按 log10 输入）。

放在 `style/` 里而不是界面模块里，理由同 `colors.py`：逻辑可单测，界面只负责传值。

对数轴的约定（重要）：matplotlib 的 `set_xlim` 接受的是**数据值**（正数），
但用户面对 τ/f 这类跨越多个数量级的轴时习惯写 `-6 ~ 2`（表示 1e-6 ~ 1e2）。
因此这里显式区分两种输入：

* `log10_x=True`  → 输入是 log10 值，写回轴时换算成 `10**value`；
* `log10_x=False` → 输入就是数据值。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

_LOGGER = logging.getLogger(__name__)

@dataclass(frozen=True)
class AxisLimits:
    """一次绘图的坐标范围设置。`None` 表示该轴不设限（自动）。"""

    x_min: Optional[float] = None
    x_max: Optional[float] = None
    y_min: Optional[float] = None
    y_max: Optional[float] = None
    log10_x: bool = True
    log10_y: bool = False
    # 纵轴改用电压（原位 DRT 热图）：按 初-末-初 三角扫描把序号映射成电位
    use_voltage_y: bool = False
    voltage_start: float = 1.5
    voltage_end: float = 4.3
    voltage_back: Optional[float] = 1.5

    @property
    def has_x(self) -> bool:
        return self.x_min is not None and self.x_max is not None

    @property
    def has_y(self) -> bool:
        return self.y_min is not None and self.y_max is not None

    def describe(self) -> str:
        parts = []
        if self.has_x:
            unit = "log10" if self.log10_x else "值"
            parts.append(f"X {self.x_min:g}~{self.x_max:g} ({unit})")
        if self.has_y:
            unit = "log10" if self.log10_y else "值"
            parts.append(f"Y {self.y_min:g}~{self.y_max:g} ({unit})")
        return "，".join(parts) if parts else "自动"


def resolve_axis_pair(low, high, *, log10_scale: bool) -> Optional[Tuple[float, float]]:
    """把一对输入换算成可以直接喂给 `set_xlim/set_ylim` 的 (low, high)。

    * 两个都给才生效（缺一个就返回 None，表示"该轴自动"）；
    * 高低颠倒时自动交换；
    * 对数输入做 `10**value` 换算，并要求结果为正、且 low < high。
    """
    if low is None or high is None:
        return None
    low, high = float(low), float(high)
    if low == high:
        raise ValueError(f"范围的两端不能相同：{low:g}")
    if low > high:
        low, high = high, low
    if log10_scale:
        # 限制在可表示的范围内，避免 10**400 之类的溢出
        low = float(np.clip(low, -300.0, 300.0))
        high = float(np.clip(high, -300.0, 300.0))
        low, high = 10.0 ** low, 10.0 ** high
    # 注意：**不**在这里做"必须为正"的检查 —— 线性轴允许 0/负值（例如 Y 范围 0~30）。
    # 对数轴传入非正值时由 matplotlib 自己报错（那是真的非法）。
    return low, high


def apply_axis_limits(ax, limits: Optional[AxisLimits]) -> bool:
    """把范围应用到坐标轴；返回是否真的改了。

    `limits=None` 或两端没给全 → 不动（保持自动）。
    对数轴若已被 matplotlib 设为 log，则 `10**value` 的结果正好是合法数据值。
    """
    if limits is None:
        return False
    changed = False

    pair_x = resolve_axis_pair(limits.x_min, limits.x_max, log10_scale=limits.log10_x)
    if pair_x is not None:
        try:
            ax.set_xlim(*pair_x)
        except Exception as exc:        # noqa: BLE001 - 对数轴收到非正值时 matplotlib 会拒绝
            _LOGGER.debug("set_xlim(%s) 失败（忽略）：%s", pair_x, exc)
        # matplotlib 对"对数轴给非正值"只警告并忽略 —— 所以以**实际结果**为准
        changed = changed or bool(np.allclose(ax.get_xlim(), pair_x, rtol=1e-9, atol=0.0))

    pair_y = resolve_axis_pair(limits.y_min, limits.y_max, log10_scale=limits.log10_y)
    if pair_y is not None:
        try:
            ax.set_ylim(*pair_y)
        except Exception as exc:        # noqa: BLE001 - 同上
            _LOGGER.debug("set_ylim(%s) 失败（忽略）：%s", pair_y, exc)
        changed = changed or bool(np.allclose(ax.get_ylim(), pair_y, rtol=1e-9, atol=0.0))

    return changed


# ---------------------------------------------------------------- 电压轴
def voltage_profile(n_points: int, v_start: float = 1.5, v_end: float = 4.3,
                    v_back: Optional[float] = None) -> np.ndarray:
    """把"时间序号"映射成电位：先由 `v_start` 充/放到 `v_end`，再回到 `v_back`。

    这正是原位 DRT 热图的纵轴含义（参考图里标的是 `Potential (V vs. Na/Na+)`，
    色标走 1.5 → 4.3 再回 1.5）。默认 `v_back = v_start`（1.5V-4.3V-1.5V）。

    分段：前半段上升（含折返点），后半段下降；两段都用线性插值，
    因此产出的长度为 `n_points`、首尾分别等于 `v_start` 与 `v_back`。
    """
    count = int(n_points)
    if count <= 0:
        return np.zeros(0, dtype=float)
    if count == 1:
        return np.array([float(v_start)], dtype=float)

    back = float(v_start if v_back is None else v_back)
    turn = count // 2                      # 折返点索引（含）
    rising = np.linspace(float(v_start), float(v_end), turn + 1)
    falling = np.linspace(float(v_end), back, count - turn)[1:]
    return np.concatenate([rising, falling])


def voltage_axis_limits(profile: np.ndarray) -> Tuple[float, float]:
    """电压轴的显示范围：取 profile 的 min/max（空数组时退回 0~1）。"""
    array = np.asarray(profile, dtype=float).ravel()
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = float(np.min(finite)), float(np.max(finite))
    if high <= low:
        high = low + 1.0
    return low, high


# ---------------------------------------------------------------- 字体与边框
# 常用字体（不保证系统都装了：装了就用，没装会回退并报告，不崩）
FONT_FAMILIES = (
    "DejaVu Sans",
    "Times New Roman",
    "Arial",
    "Helvetica",
    "Microsoft YaHei",       # 中文
    "SimHei",                # 中文黑体
    "SimSun",                # 中文宋体
    "Courier New",
)
_DEFAULT_FONT = "DejaVu Sans"


def available_font_families() -> list:
    """列出当前 matplotlib 真正能用的字体（顺序与 FONT_FAMILIES 一致）。"""
    from matplotlib import font_manager

    names = {entry.name for entry in font_manager.fontManager.ttflist}
    usable = [name for name in FONT_FAMILIES if name in names]
    return usable or [_DEFAULT_FONT]


def resolve_font(family: Optional[str]) -> str:
    """把用户选的字体名解析成实际可用的名字；不可用则回退到默认字体。"""
    if not family:
        return _DEFAULT_FONT
    from matplotlib import font_manager

    names = {entry.name for entry in font_manager.fontManager.ttflist}
    return family if family in names else _DEFAULT_FONT


@dataclass(frozen=True)
class TextStyle:
    """字体 / 刻度 / 边框的外观设置（逻辑放在 style 包，界面只负责传值）。"""

    family: str = _DEFAULT_FONT
    size: float = 11.0
    tick_width_x: float = 0.8
    tick_width_y: float = 0.8
    tick_length_x: float = 3.5
    tick_length_y: float = 3.5
    spine_width: float = 1.0
    show_title: bool = True
    show_x_label: bool = True
    show_y_label: bool = True
    # 刻度**数字**（tick labels）的显隐，与轴标题（axis label）不是一回事
    show_tick_labels_x: bool = True
    show_tick_labels_y: bool = True
    # 纵轴刻度线方向：out（默认）/ in / none（不显示）
    y_tick_direction: str = "out"
    # 轴标签是否加粗（X / Y 分别控制）
    x_label_bold: bool = True
    y_label_bold: bool = True
    # 轴标签单独的字体 / 字号 / 内容
    # （None = 沿用上面的 family / size，以及渲染时自动生成的文字）
    x_label_family: Optional[str] = None
    y_label_family: Optional[str] = None
    x_label_size: Optional[float] = None
    y_label_size: Optional[float] = None
    x_label_text: Optional[str] = None
    y_label_text: Optional[str] = None

    def describe(self) -> str:
        return (f"{self.family} {self.size:g}pt，刻度 X{self.tick_width_x:g}/"
                f"Y{self.tick_width_y:g}，长度 {self.tick_length_x:g}/{self.tick_length_y:g}，"
                f"边框 {self.spine_width:g}")


def apply_text_and_frame(ax, style: Optional[TextStyle]) -> bool:
    """把字体大小/粗细应用到坐标轴；返回是否生效。

    覆盖：标题、轴标签、刻度标签字号、X/Y 刻度线粗细（可分别设）、四条边框粗细。
    字号与粗细一律夹到正数（0 会让 matplotlib 报警或画不出东西）。
    """
    if style is None:
        return False

    family = resolve_font(style.family)
    size = max(1.0, float(style.size))
    tick_x = max(0.1, float(style.tick_width_x))
    tick_y = max(0.1, float(style.tick_width_y))
    length_x = max(0.0, float(style.tick_length_x))
    length_y = max(0.0, float(style.tick_length_y))
    spine = max(0.1, float(style.spine_width))

    # 标题 / 轴标签：可分别隐藏（用户要求"图片里的几个标签可以控制是否显示"）
    ax.title.set_visible(bool(style.show_title))
    if style.show_title:
        ax.title.set_fontsize(size)
        ax.title.set_fontfamily(family)

    # 轴标签：内容可手填（支持 $…$ 上下标），字体与字号都可各自覆盖，显隐也独立
    for axis, visible, text, own_size, own_family, bold in (
            (ax.xaxis, style.show_x_label, style.x_label_text,
             style.x_label_size, style.x_label_family, style.x_label_bold),
            (ax.yaxis, style.show_y_label, style.y_label_text,
             style.y_label_size, style.y_label_family, style.y_label_bold)):
        if text is not None:
            # 不成对的 $ 由 matplotlib 按字面渲染（实测不会崩），不再做无效分支
            axis.label.set_text(text)
        axis.label.set_visible(bool(visible))
        if visible:
            axis.label.set_fontsize(max(1.0, float(own_size if own_size else size)))
            axis.label.set_fontfamily(resolve_font(own_family) if own_family else family)
            axis.label.set_fontweight("bold" if bold else "normal")

    # 刻度：粗细与**长度**都可分别控制；标签字号按同一个 size
    # labelbottom / labelleft 控制刻度**数字**是否显示（用户要求纵轴数字可关）
    ax.tick_params(axis="x", width=tick_x, length=length_x, labelsize=size,
                   labelfontfamily=family, labelbottom=bool(style.show_tick_labels_x))
    # 纵轴刻度线：三条路（无 / 向外 / 向内）；"不显示" 用 length=0 表达
    y_dir = (style.y_tick_direction or "out").strip().lower()
    if y_dir not in ("out", "in", "none"):
        y_dir = "out"
    y_len = 0.0 if y_dir == "none" else length_y
    ax.tick_params(axis="y", width=tick_y, length=y_len, labelsize=size,
                   labelfontfamily=family, labelleft=bool(style.show_tick_labels_y),
                   direction="out" if y_dir == "none" else y_dir)
    ax.tick_params(which="minor", axis="x", width=tick_x, length=length_x * 0.6)
    ax.tick_params(which="minor", axis="y", width=tick_y,
                   length=0.0 if y_dir == "none" else y_len * 0.6,
                   direction="out" if y_dir == "none" else y_dir)

    for spine_object in ax.spines.values():
        spine_object.set_linewidth(spine)

    return True


def folded_tick_positions(n_points: int, bottom_shift: float = 0.0,
                          top_shift: float = 0.0) -> list:
    """折叠轴的三个刻度位置，允许把**下边沿**上移、**上边沿**下移（位置单位）。

    用户要求"纵轴上边沿和下边沿的电压标签上下移动，并且分别控制"：
    * `bottom_shift > 0`  → 下边沿标签往上挪；
    * `top_shift > 0`     → 上边沿标签往下挪；
    中点固定在 `(n-1)/2`，且结果按升序返回、夹在轴范围内。
    """
    count = int(n_points)
    if count < 2:
        return [0.0]
    span = float(count - 1)
    # 关键：偏移上限只能到 45% 跨度。否则边沿标签会贴到中点、三点重合，
    # matplotlib 会抛 "FixedLocator locations (2) != labels (3)"（实测踩过）。
    limit = 0.45 * span
    low = float(np.clip(bottom_shift, 0.0, limit))
    high = float(np.clip(top_shift, 0.0, limit))
    mid = span / 2.0
    return [low, mid, span - high]
