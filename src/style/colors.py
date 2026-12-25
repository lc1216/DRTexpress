# style/colors.py
"""颜色与色标：色阶目录、颜色解析、色标范围钳制、超出范围的颜色。

设计目标（按用户要求）：

1. **默认钳制**：色标范围取 [vmin, vmax]，**高于 vmax 的值用 vmax 处的颜色，
   低于 vmin 的值用 vmin 处的颜色** —— 也就是"超出范围就用边界颜色"，
   而不是被丢掉或者把色标撑大。
2. **可手动设定**：vmin/vmax 可显式给出；不给则按数据自动。
3. **超出范围的颜色可自定义**：用取色器或 RGB/HEX 文本指定 `under` / `over`；
   不指定时 `under` = 色阶首色、`over` = 色阶末色（这正是"用边界颜色"的含义）。

本模块**不依赖 Qt**，便于单元测试；界面侧只负责把文本/取色器结果传进来。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------ 鸢系列配色
# 代号鸢角色配色卡（16 张）：颜色顺序与配色卡从左到右一致。
# 16 色卡用图中标注的 R/G/B，3~5 色卡用图中标注的 HEX；key 用 ASCII，
# 只用于配置 / QSettings 持久化，中文名只用于界面显示。
YUAN_SERIES_TITLE = "鸢系列（代号鸢角色配色）"
YUAN_PALETTES: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("yuan_guonvwang", "郭女王", (
        "#636AE0", "#5B85D9", "#52A1D3", "#4ABCCC", "#67C7D0", "#84D2D3",
        "#A1DDD7", "#A9E2CA", "#B1E7BE", "#B9ECB1", "#C8F1B5", "#D8F7BA",
        "#E7FCBE", "#EDF8C2", "#F4F4C5", "#FAF0C9",
    )),
    ("yuan_liubao", "刘豹", (
        "#3E7EB0", "#5190B8", "#64A2BF", "#78B4C7", "#8EC5D0", "#AED6DE",
        "#CFE6EB", "#EFF7F8", "#FCF8F0", "#F7E9D3", "#F1DAB6", "#EBCC98",
        "#E5B581", "#DE9B6C", "#D88257", "#D16842",
    )),
    ("yuan_anqi", "安期", (
        "#1B3B71", "#2D60A3", "#3F85D5", "#59A2F1", "#7CB8F6", "#9FCEFC",
        "#C5E2FD", "#ECF5FE", "#FEFBEF", "#FDF2CE", "#FBEAAD", "#F7E4A9",
        "#F3DDA6", "#F0D7A1", "#EDD09A", "#EAC994",
    )),
    ("yuan_zhangfei", "张飞", (
        "#2F404B", "#689586", "#E49BAE",
    )),
    ("yuan_zhangjiao", "张角", (
        "#282626", "#C0362D", "#F4B942",
    )),
    ("yuan_liuzhang", "刘璋", (
        "#1F7289", "#9D2B26", "#2E3879", "#8DCECA", "#E5CE8A",
    )),
    ("yuan_pangde", "庞德", (
        "#8F1A1F", "#715A55", "#DBC3A5",
    )),
    ("yuan_mateng", "马腾", (
        "#B19360", "#494573", "#775248", "#BC5A2B", "#F2E7B0",
    )),
    ("yuan_achan", "阿蝉·貂蝉", (
        "#D85467", "#FFAFAB", "#7D71A6", "#829294", "#E9BD8A",
    )),
    ("yuan_fazheng", "法正", (
        "#635A93", "#7A3769", "#3365D7", "#90D9D9", "#B6D3DF",
    )),
    ("yuan_zhangliao3", "张辽（三色）", (
        "#BE4653", "#6E5D55", "#62AEB4",
    )),
    ("yuan_zhangliao5", "张辽（五色）", (
        "#BE4653", "#6E5D55", "#62AEB4", "#A9BBB7", "#19375E",
    )),
    ("yuan_zhugeliang", "诸葛亮", (
        "#374771", "#425382", "#4D5E94", "#586AA5", "#607BA4", "#678BA4",
        "#6F9CA3", "#84B1B2", "#9AC7C0", "#AFDCCF", "#BBE5D5", "#C6EEDB",
        "#D2F7E1", "#E0F7D4", "#EFF6C7", "#FDF6BA",
    )),
    ("yuan_zhugejin", "诸葛瑾", (
        "#29466A", "#305591", "#3764B8", "#5484CC", "#87B4CF", "#BAE4D1",
        "#D6EBD0", "#F1F2CF", "#FBE0BF", "#F2B59E", "#E9897E", "#D36F69",
        "#BD5554", "#A84041", "#932F2E", "#7E1E1C",
    )),
    ("yuan_pangxi", "庞羲", (
        "#788064", "#828B6D", "#8C9676", "#96A27E", "#A0AD87", "#AAB890",
        "#B8C39C", "#C6CEA7", "#D3DAB3", "#E1E5BE", "#EFF0CA", "#F1EFC9",
        "#F2EEC8", "#F4EDC6", "#F5ECC5", "#F7EBC4",
    )),
    ("yuan_xixue", "戏学", (
        "#1A4B3F", "#24534A", "#2E5B55", "#476C57", "#708750", "#99A14A",
        "#B8BB56", "#D7D663", "#EAE67B", "#F1ED9F", "#F9F4C3", "#FBF2A3",
        "#FDF184", "#FCE365", "#F9CA48", "#F5B12B",
    )),
    ("yuan_chendeng_taiwang", "陈登·泰王", (
        "#6FB0B7", "#82BBC1", "#95C5CA", "#A9D0D4", "#BCDADD", "#CFE5E7",
        "#E2EFF1", "#F5FAFA", "#FDF7F4", "#F9E7DE", "#F6D7C8", "#F2C7B2",
        "#EEB79B", "#EAA785", "#E7976F", "#E38759",
    )),
    ("yuan_chendeng", "陈登", (
        "#2E3D45", "#314A54", "#345763", "#386473", "#3B7080", "#3F7986",
        "#44828C", "#488B93", "#5A9B9E", "#7AB2AF", "#9AC9C0", "#BADFD1",
        "#CAE8D5", "#D5EBD6", "#DFEFD7", "#EAF2D7",
    )),
    ("yuan_huanxing", "唤星", (
        "#F5D288", "#7954B5", "#89AAED",
    )),
    ("yuan_shuangshe", "双蛇", (
        "#383838", "#54534E", "#706D64", "#8C887A", "#A8A28F", "#C4BDA5",
        "#E0D7BB", "#FCF2D1", "#F6D9B9", "#F0C1A0", "#EAA888", "#E48F70",
        "#DE7658", "#D85E3F", "#D24527",
    )),
    ("yuan_kongrong", "孔融", (
        "#2D7767", "#434092", "#9D341A", "#294452", "#E1C37D",
    )),
    ("yuan_manchong", "满宠", (
        "#5B7D80", "#0B0F11", "#7F3440",
    )),
    ("yuan_sunquan", "孙权", (
        "#BD3B49", "#394A88", "#7FB59F", "#5B5550", "#EAD39E",
    )),
    ("yuan_shizimiao_fuzhu", "史子眇·赴烛", (
        "#3A4895", "#A1CAC4", "#323433", "#ECCF8B", "#B5ABDA",
    )),
    ("yuan_shizimiao", "史子眇", (
        "#1E626B", "#336F69", "#477B68", "#5C8866", "#709465", "#85A163",
        "#9BB37A", "#B1C592", "#C7D6A9", "#DDE8C1", "#F3FAD8", "#E9E5BE",
        "#DFD1A5", "#D5BC8B", "#CBA872", "#C19358",
    )),
    ("yuan_xunyou", "荀攸", (
        "#0AB69B", "#355EA0", "#71B4BB", "#B6654F", "#F8E8AC",
    )),
    ("yuan_zhenmi", "甄宓", (
        "#99291F", "#3C3A36", "#65C4DA",
    )),
    ("yuan_zhongyao", "钟繇", (
        "#1E4B4E", "#3C6366", "#5A7B7D", "#789395", "#96ABAC", "#B4C3C4",
        "#D2DBDC", "#F0F3F3", "#F8F1F2", "#EBD5D7", "#DEB8BC", "#D09CA2",
        "#C38087", "#B6646C", "#A84752", "#9B2B37",
    )),
    ("yuan_zhugedan", "诸葛诞", (
        "#775D7E", "#845F7A", "#926075", "#9F6271", "#AC636C", "#BA6568",
        "#C76764", "#D4685F", "#DD7161", "#E28168", "#E6916F", "#EAA177",
        "#EFB27E", "#F3C285", "#F8D28D", "#FCE294",
    )),
    ("yuan_furong3", "傅融（三色）", (
        "#4A588A", "#4C4C5C", "#D1C08C",
    )),
    ("yuan_furong16", "傅融（十六色）", (
        "#40414F", "#484857", "#4E4E60", "#50526A", "#525675", "#545980",
        "#565D8B", "#5C6497", "#656EA5", "#6F79B2", "#7883C0", "#828DCE",
        "#97A2D8", "#B1B9E2", "#CBD0EC", "#E5E8F5",
    )),
    ("yuan_sunce4", "孙策（四色）", (
        "#B08D7D", "#A51912", "#3D5463", "#F7D376",
    )),
    ("yuan_sunce16", "孙策（十六色）", (
        "#3D5463", "#566873", "#6F7D84", "#899194", "#A2A6A4", "#BBBAB4",
        "#D4CEC5", "#EDE3D5", "#F4DFCF", "#E9C3B4", "#DEA699", "#D28A7E",
        "#C76E63", "#BC5248", "#B0352D", "#A51912",
    )),
    ("yuan_yuanji5", "袁基（五色）", (
        "#D3E3E4", "#1F6365", "#967F83", "#D37F6C", "#C1B1A2",
    )),
    ("yuan_yuanji16", "袁基（十六色）", (
        "#1F6365", "#3D787A", "#5B8D8E", "#79A1A3", "#96B6B7", "#B4CBCC",
        "#D2E0E0", "#F0F5F5", "#FCF6F5", "#F6E5E2", "#F0D4CE", "#EAC3BA",
        "#E5B2A7", "#DFA193", "#D99080", "#D37F6C",
    )),
    ("yuan_liubian", "刘辩", (
        "#39332E", "#534E4A", "#6E6966", "#888582", "#A3A09D", "#BDBBB9",
        "#D7D6D5", "#F2F1F1", "#F9F0F1", "#EED3D5", "#E2B6BA", "#D7999E",
        "#CB7C82", "#C05F66", "#B4424B", "#A9252F",
    )),
    ("yuan_zuoci", "左慈", (
        "#CAC8EF", "#D1CFF1", "#D8D7F3", "#DFDEF5", "#E6E5F8", "#EDEDFA",
        "#F4F4FC", "#FBFBFE", "#F9FBF8", "#EDF3EB", "#E1ECDE", "#D5E4D1",
        "#C9DCC4", "#BDD4B6", "#B1CDA9", "#A5C59C",
    )),
    ("yuan_chenqun", "陈群", (
        "#4C74D6", "#618AE1", "#76A0EC", "#8AB6F7", "#A1CAFE", "#BCD7F8",
        "#D7E4F2", "#F2F1EC", "#FFF6E0", "#FFF2CF", "#FFEFBE", "#FFEBAD",
        "#FEDD9B", "#FCCC88", "#FABB75", "#F8AA62",
    )),
    ("yuan_chenying", "陈应", (
        "#5B62DF", "#6781D9", "#74A1D3", "#80C0CD", "#8DD9C6", "#9BDCC0",
        "#A9E0BA", "#B8E3B4", "#C6E6B7", "#D4E9C3", "#E2ECCF", "#F0EEDB",
        "#F2E4D4", "#F0D6C6", "#EDC8B9", "#EBBAAB",
    )),
)
YUAN_COLORMAP_COLORS = {key: colors for key, _name, colors in YUAN_PALETTES}


def _yuan_choice_label(name: str, colors: Tuple[str, ...]) -> str:
    # "张辽（三色）/（五色）" 名字里已有色数标识，不再重复追加"（3 色）"
    if "色）" in name:
        return f"鸢·{name}"
    return f"鸢·{name}（{len(colors)} 色）"


YUAN_COLORMAP_CHOICES = tuple(
    (_yuan_choice_label(name, colors), key)
    for key, name, colors in YUAN_PALETTES
)
# Colormap 下拉里只放一个"鸢系列"入口；点击它弹出配色选择窗（配色选择不关闭窗口，
# 点 Close 才退出），选中的配色存到 _yuan_key。
YUAN_CHOICE_KEY = "yuan"
YUAN_CHOICE_LABEL = f"{YUAN_SERIES_TITLE}…"

# 色阶目录（原来写死在 modules/drt_batch.py 里，现在集中到这里）
COLORMAP_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("Coolwarm (冷暖红蓝渐变)", "coolwarm"),
    ("Jet (经典彩虹色)", "jet"),
    ("Rainbow (多彩霓虹色)", "rainbow"),
    ("Seismic (极化深演红蓝)", "seismic"),
    ("Viridis (高对比学术翠绿)", "viridis"),
    ("Plasma (炫光极光黄紫)", "plasma"),
    ("Inferno (暗夜炽热熔岩)", "inferno"),
    ("Spectral (对称光谱蓝绿红)", "Spectral"),
    ("RdYlBu (经典红黄深蓝)", "RdYlBu"),
    ("Ocean (深海渐变)", "ocean"),
    # 鸢系列：不直接展开 16 张配色卡，点这一项会弹出配色选择窗（界面侧实现）
    (YUAN_CHOICE_LABEL, YUAN_CHOICE_KEY),
    # 自定义渐变：双色/三色在同一个弹窗里选，颜色也用同一个控件设置
    ("自定义渐变（双色 / 三色）", "custom"),
)
DEFAULT_COLORMAP = "coolwarm"

# 自定义渐变的键与默认颜色（默认取 coolwarm 的两端 + 中间放浅灰白）
# "custom" 是新的统一键；custom2 / custom3 保留为旧别名
CUSTOM_CMAP_KEYS = ("custom", "custom2", "custom3")
DEFAULT_CUSTOM_COLORS = ("#3B4CC0", "#B40426", "#F2F2F2")


def colormap_keys() -> list:
    return [key for _, key in COLORMAP_CHOICES]


def is_yuan_colormap(key: Optional[str]) -> bool:
    """是否为"鸢系列"配色（代号鸢角色配色卡）。"""
    return str(key or "") in YUAN_COLORMAP_COLORS


def yuan_colormap_name(key: Optional[str]) -> Optional[str]:
    """鸢系列配色的中文名；不是鸢系列时返回 None。"""
    for name_key, name, _colors in YUAN_PALETTES:
        if name_key == str(key or ""):
            return name
    return None


def build_yuan_colormap(key: str):
    """按配色卡从左到右的颜色顺序构造连续渐变；未知 key 返回 None。"""
    colors = YUAN_COLORMAP_COLORS.get(str(key or ""))
    if not colors:
        return None
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(str(key), list(colors), N=256)


# ------------------------------------------------------------------ 颜色解析
def parse_color(text: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    """把用户输入的文本解析成 RGBA（0~1）。无法解析返回 None。

    支持：
    * `#RGB` / `#RRGGBB` / `#RRGGBBAA`
    * `R,G,B` 或 `R,G,B,A`（0~255 整数，或 0~1 小数；两者都接受）
    * matplotlib 颜色名（`red`、`steelblue` …）
    * 空/None → None（表示"用色阶自身的边界颜色"）
    """
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None

    if raw.startswith("#"):
        try:
            return mcolors.to_rgba(raw)
        except ValueError:
            return None

    if "," in raw:
        parts = [item.strip() for item in raw.split(",")]
        if len(parts) not in (3, 4):
            return None
        try:
            values = [float(item) for item in parts]
        except ValueError:
            return None
        if any(value < 0 for value in values):
            return None
        # 全是 0~1 视为归一化，否则按 0~255 处理
        if all(value <= 1.0 for value in values):
            rgba = values
        else:
            if any(value > 255 for value in values):
                return None
            rgba = [value / 255.0 for value in values]
        if len(rgba) == 3:
            rgba.append(1.0)
        return tuple(float(channel) for channel in rgba)

    try:
        return mcolors.to_rgba(raw)
    except ValueError:
        return None


def format_color(rgba: Optional[Sequence[float]]) -> str:
    """RGBA(0~1) → `#RRGGBB`（忽略 alpha）；None → 空字符串。"""
    if rgba is None:
        return ""
    return mcolors.to_hex(tuple(float(channel) for channel in rgba[:3]))


# ------------------------------------------------------------------ 范围解析
def resolve_range(values, vmin: Optional[float] = None, vmax: Optional[float] = None
                  ) -> Tuple[float, float]:
    """决定色标范围：显式给的值优先，其余按数据的有限值自动取。

    * vmin > vmax 时自动交换（并保持"小值在下限"的直觉）；
    * 全是 NaN/inf 时退回 (0, 1)，避免 matplotlib 报错。
    """
    array = np.asarray(values, dtype=float).ravel()
    finite = array[np.isfinite(array)]
    low = float(np.min(finite)) if finite.size else 0.0
    high = float(np.max(finite)) if finite.size else 1.0
    if high <= low:
        high = low + 1.0

    resolved_min = low if vmin is None else float(vmin)
    resolved_max = high if vmax is None else float(vmax)
    if resolved_max < resolved_min:
        resolved_min, resolved_max = resolved_max, resolved_min
    if resolved_max == resolved_min:
        resolved_max = resolved_min + 1.0
    return resolved_min, resolved_max


# ------------------------------------------------------- 色阶 + 超出范围颜色
def is_custom_cmap(key: Optional[str]) -> bool:
    """是否为"自定义渐变"（双色/三色），颜色由外部传入。"""
    return str(key or "") in CUSTOM_CMAP_KEYS


def resolve_custom_colors(colors=None) -> list:
    """把用户给的 2/3 个颜色文本解析成 RGBA 列表；解析失败的项退回默认色。

    返回**固定 3 个**（双色渐变只用前两个）—— 界面无需关心缺项。
    """
    resolved = []
    for index, default in enumerate(DEFAULT_CUSTOM_COLORS):
        raw = colors[index] if colors is not None and index < len(colors) else None
        parsed = parse_color(raw)
        resolved.append(parsed if parsed is not None else parse_color(default))
    return resolved


def build_custom_cmap(colors=None, name: str = "custom"):
    """按 2 或 3 个颜色建渐变。

    * 给 2 个颜色 → 两端（起点 / 终点）；
    * 给 3 个颜色 → 起点 / **中间（落在 0.5）** / 终点。

    参数 `name` 只用于色阶命名（旧的 "custom2"/"custom3" 仍能传）。
    """
    from matplotlib.colors import LinearSegmentedColormap

    given = list(colors) if colors is not None else []
    first, second, third = resolve_custom_colors(colors)
    if len(given) >= 3:
        stops = [(0.0, first), (0.5, second), (1.0, third)]
    else:
        stops = [(0.0, first), (1.0, second)]
    return LinearSegmentedColormap.from_list(name or "custom", stops)


def build_cmap(key: str = DEFAULT_COLORMAP,
               under: Optional[str] = None,
               over: Optional[str] = None,
               colors=None,
               reverse: bool = False):
    """取色阶，并把"超出范围的颜色"设好。

    `under`/`over` 不给时，默认取色阶自身的首/末色 —— 这样"高于上限用上限颜色、
    低于下限用下限颜色"，也就是用户要的默认钳制行为。

    `key` 为 `custom2` / `custom3` 时用 `colors` 现场构造渐变
    （双色：两端；三色：起点 / 中间 / 终点）；`yuan_*` 键按鸢系列配色卡构造渐变。
    """
    # 防御：若调用方把下拉框里的组合项 "yuan" 直接传进来，退回配色卡第一个（界面会解析成具体配色）
    if key == YUAN_CHOICE_KEY:
        key = YUAN_PALETTES[0][0]
    if is_custom_cmap(key):
        # 自定义渐变本身已经把颜色顺序写死（起点→终点），反转对它没有意义，
        # 因此这里**忽略** reverse（界面也会把反转开关禁用并提示）
        try:
            base = build_custom_cmap(colors, name=key)
        except Exception:
            base = plt.get_cmap(DEFAULT_COLORMAP)
    else:
        if is_yuan_colormap(key):
            base = build_yuan_colormap(key) or plt.get_cmap(DEFAULT_COLORMAP)
        else:
            base = plt.get_cmap(key or DEFAULT_COLORMAP)
        if reverse:
            try:
                base = base.reversed()
            except Exception:
                base = base.reversed(name=getattr(base, "name", "reversed"))
    cmap = base.copy()

    under_rgba = parse_color(under)
    over_rgba = parse_color(over)
    if under_rgba is None:
        under_rgba = base(0.0)
    if over_rgba is None:
        over_rgba = base(1.0)
    cmap.set_under(under_rgba)
    cmap.set_over(over_rgba)
    return cmap


def bake_boundary_colors(cmap, under=None, over=None):
    """把 under/over 颜色**烤进色阶两端**，返回新色阶。

    为什么需要：`contourf` 只有在 `extend != 'neither'` 时才会给超范围区域上色
    （走 `set_under/set_over`）。而"平头"色条正好要求 `extend='neither'`，
    于是超范围值变成**白色未填充**（用户报告："超出规定值的颜色没有应用上"）。

    平头 + 自定义越界色的正解：
    1. 数据夹到 [vmin, vmax]（由调用方 `np.clip`）；
    2. 色阶的**两端**直接换成 under/over 颜色 —— 被夹住的值就落在端点上，
       从而画出用户要的颜色，且色条仍是齐平的。
    """
    from matplotlib.colors import ListedColormap

    under_rgba = parse_color(under)
    over_rgba = parse_color(over)
    if under_rgba is None and over_rgba is None:
        return cmap

    samples = np.linspace(0.0, 1.0, 256)
    try:
        colors = np.array([cmap(value) for value in samples], dtype=float)
    except Exception:
        return cmap
    if under_rgba is not None:
        colors[0] = under_rgba
    if over_rgba is not None:
        colors[-1] = over_rgba

    baked = ListedColormap(colors, name=getattr(cmap, "name", "baked"))
    # 越界色同样设上，避免矢量后端/其它渲染路径回退
    baked.set_under(under_rgba if under_rgba is not None else cmap.get_under())
    baked.set_over(over_rgba if over_rgba is not None else cmap.get_over())
    return baked


@dataclass(frozen=True)
class ColorLimits:
    """一次绘图的色标配置：范围、色阶（含 under/over）、colorbar 的 extend。"""

    vmin: float
    vmax: float
    cmap: object
    extend: str          # 'neither' / 'min' / 'max' / 'both'
    clamped_low: int     # 被压到下限的样本数
    clamped_high: int    # 被压到上限的样本数

    def describe(self) -> str:
        return (f"color {self.vmin:g} ~ {self.vmax:g}"
                f"（低于下限 {self.clamped_low} 点、高于上限 {self.clamped_high} 点按边界颜色）")


def color_limits(values, colormap: str = DEFAULT_COLORMAP,
                 vmin: Optional[float] = None, vmax: Optional[float] = None,
                 under: Optional[str] = None, over: Optional[str] = None,
                 extend: Optional[str] = None, colors=None,
                 reverse: bool = False) -> ColorLimits:
    """一次算好色标所需的一切（范围、色阶、extend、越界点数）。

    `extend`：None 时自动判断 —— 只有**自定义**了 under/over 才加箭头
    （默认钳制不画箭头，因为边界颜色本来就是色阶自身的首末色）。

    `colors`：仅在自定义渐变（custom2/custom3）时使用，必须转发给 `build_cmap`，
    否则 2D 热图会拿不到用户选的渐变颜色（曾经漏过，用户报告"二维颜色没被应用"）。
    """
    array = np.asarray(values, dtype=float).ravel()
    finite = array[np.isfinite(array)]
    low, high = resolve_range(finite, vmin, vmax)

    clamped_low = int(np.sum(finite < low))
    clamped_high = int(np.sum(finite > high))

    if extend is None:
        custom = parse_color(under) is not None or parse_color(over) is not None
        extend = "both" if custom else "neither"
    if extend not in ("neither", "min", "max", "both"):
        raise ValueError(f"extend 只能是 neither/min/max/both，收到 {extend!r}")

    return ColorLimits(
        vmin=low, vmax=high, cmap=build_cmap(colormap, under, over, colors, reverse),
        extend=extend, clamped_low=clamped_low, clamped_high=clamped_high,
    )
