# core/config.py
"""反演参数的唯一来源（single source of truth）。

调用方必须知道的事实：

* `to_text()` 写出的模板**必定包含全部模型字段**并自带 `Schema_Version`；
  单谱模块导出模板、批量模块读取模板都只经由这里，两边不可能再各用一套默认值。
* `from_text()` 对「旧版本 / 版本未知 / 缺字段 / 键名拼错 / 值非法 / 校验不过」
  一律抛 `ConfigError`，**绝不静默取默认值**——静默补默认正是"同一份数据两条
  路径算出不同结果"的根源。
* `validate()` 返回问题清单（空列表 = 可用），每条都带模板键名，UI 可直接展示。
* 字段与模板键名的对应关系集中在 `_FIELDS` 一张表里，序列化、解析、类型校验
  都由它驱动，新增参数只需改这一处。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

SCHEMA_VERSION = 5  # v5: 新增 Noise_Model / Huber_K（稳健加权）


class ConfigError(ValueError):
    """模板不可用：旧版本、字段缺失、键名拼错、值非法或校验不通过。"""


# (字段名, 模板键名, 类型) —— 唯一的事实来源
_FIELDS = (
    ("mode", "Global_Mode", str),
    ("framework", "Framework", str),
    ("data_used", "Data_Used", str),
    ("use_L0", "Use_L0", bool),
    ("use_C0", "Use_C0", bool),
    ("use_diff", "Use_Diff_Model", bool),
    ("tau_diff", "Tau_Diff", float),
    ("reg_kernel", "Reg_Kernel", str),
    ("sparsity_alpha", "Sparsity_Alpha", float),
    ("deriv_order", "Deriv_Order", str),
    ("use_edge", "Use_Edge", bool),
    ("basis_type", "Basis_Type", str),
    ("rbf_shape", "RBF_Shape", str),
    ("rbf_val", "RBF_Val", float),
    ("use_gcv", "Use_GCV", bool),
    ("lam_manual", "Manual_Lambda", float),
    ("density", "Grid_Density", int),
    ("tau_ext", "Tau_Ext", float),
    ("f_min", "f_min", float),
    ("f_max", "f_max", float),
    ("bayes_method", "Bayes_Method", str),
    ("ard_max_iter", "ARD_Max_Iter", int),
    ("ard_tol", "ARD_Tol", float),
    ("ci_method", "CI_Method", str),
    ("peak_deconv_enabled", "Peak_Deconv_Enabled", bool),
    ("peak_tau_positions", "Peak_Tau_Positions", tuple),
    ("peak_model", "Peak_Model", str),
    ("peak_n_selection", "Peak_N_Selection", str),
    ("area_cm2", "Area_cm2", float),
    ("noise_model", "Noise_Model", str),
    ("huber_k", "Huber_K", float),
)

_KEY_BY_FIELD = {name: key for name, key, _ in _FIELDS}
_FIELD_BY_KEY = {key: name for name, key, _ in _FIELDS}
_TYPE_BY_FIELD = {name: kind for name, _, kind in _FIELDS}

_FRAMEWORKS = ("Discrete Regularization", "Basis Functions")
_DATA_SOURCES = ("Combined Re-Im Data", "Re Data", "Im Data")
_REG_KERNELS = ("Elastic Net", "Standard L2", "TV Regularization")
_DERIV_ORDERS = ("1st-order", "2nd-order")
_BASIS_TYPES = ("Gaussian", "C4 Matern", "C2 Matern", "B-Splines", "Piecewise Linear")
_RBF_SHAPES = ("FWHM Coefficient", "Shape Factor")
_MODES = ("Standard DRT", "Bayesian DRT")
_PEAK_MODELS = ("Pseudo-Voigt", "ZARC (Cole-Cole)", "Cole-Davidson (CD)")
_PEAK_N_SELECTION = ("Manual", "Auto (BIC)")
_NOISE_MODELS = ("Gaussian", "Huber (robust)")


def available_noise_models() -> tuple:
    """可用的噪声模型（界面与校验共用这一份定义，避免两处漂移）。"""
    return tuple(_NOISE_MODELS)


def available_ci_methods(mode: str) -> tuple:
    """该模式下可用的置信区间方法（界面与校验共用这一份定义，避免两处漂移）。"""
    return tuple(_CI_METHODS.get(mode, ()))
_BAYES_METHODS = ("Analytical (MAP)", "ARD Regression (Sklearn)")
_CI_METHODS = {
    "Standard DRT": ("None", "KKT Active Set", "Bootstrap Residuals", "Bootstrap Wild",
                     "Bayesian Covariance", "Bayesian Posterior Sampling",
                     "Marginalized Lambda (Evidence)"),
    "Bayesian DRT": ("None", "Bayesian Posterior", "Bayesian Covariance",
                     "Bayesian Posterior Sampling", "Marginalized Lambda (Evidence)"),
}

_BOOL_TRUE = ("true", "1", "yes", "on")
_BOOL_FALSE = ("false", "0", "no", "off")


@dataclass
class DRTConfig:
    """一次反演所需的全部参数（含模型、网格、正则化、置信区间与分峰初值）。"""

    mode: str = "Standard DRT"
    framework: str = "Discrete Regularization"
    data_used: str = "Combined Re-Im Data"

    use_L0: bool = False
    use_C0: bool = False
    use_diff: bool = False
    tau_diff: float = 5.0

    reg_kernel: str = "Elastic Net"
    sparsity_alpha: float = 0.15
    deriv_order: str = "2nd-order"
    use_edge: bool = True

    basis_type: str = "Gaussian"
    rbf_shape: str = "FWHM Coefficient"
    rbf_val: float = 2.0

    use_gcv: bool = True
    lam_manual: float = 0.001
    density: int = 20
    tau_ext: float = 1000.0

    f_min: float = 0.0
    f_max: float = 1e9

    bayes_method: str = "Analytical (MAP)"
    ard_max_iter: int = 300
    ard_tol: float = 1e-3

    ci_method: str = "None"

    peak_deconv_enabled: bool = False
    peak_tau_positions: tuple = ()
    peak_model: str = "Pseudo-Voigt"   # 可选物理核: Pseudo-Voigt / ZARC (Cole-Cole)
    peak_n_selection: str = "Manual"   # Manual / Auto (BIC)
    area_cm2: float = 0.0              # >0 时在报告中额外给出 Ω·cm² 归一化列（拟合本身不变）
    noise_model: str = "Gaussian"      # "Gaussian" / "Huber (robust)"：后者对坏频点降权
    huber_k: float = 1.345             # Huber 阈值（以 MAD 尺度为单位）；1.345 对应高斯 95% 效率

    # ------------------------------------------------------------------ 校验
    def validate(self) -> list:
        """返回问题清单；空列表表示该配置可用。每条都带模板键名。"""
        problems = []

        def problem(field_name, message):
            problems.append(f"{_KEY_BY_FIELD[field_name]}: {message}")

        # 有限性先行：NaN 参与的比较一律为 False，后面所有区间/大小检查都会放行。
        for field_name in ("tau_ext", "sparsity_alpha", "rbf_val", "lam_manual",
                           "tau_diff", "ard_tol", "huber_k", "area_cm2",
                           "f_min", "f_max"):
            value = float(getattr(self, field_name))
            if not math.isfinite(value):
                problem(field_name, f"必须是有限数值，当前 {value!r}")

        if self.mode not in _MODES:
            problem("mode", f"未知模式 {self.mode!r}，可选 {_MODES}")
        if self.framework not in _FRAMEWORKS:
            problem("framework", f"未知框架 {self.framework!r}，可选 {_FRAMEWORKS}")
        if self.data_used not in _DATA_SOURCES:
            problem("data_used", f"未知数据源 {self.data_used!r}，可选 {_DATA_SOURCES}")
        if self.reg_kernel not in _REG_KERNELS:
            problem("reg_kernel", f"未知正则化算法 {self.reg_kernel!r}，可选 {_REG_KERNELS}")
        if self.deriv_order not in _DERIV_ORDERS:
            problem("deriv_order", f"未知导数阶 {self.deriv_order!r}，可选 {_DERIV_ORDERS}")
        if self.basis_type not in _BASIS_TYPES:
            problem("basis_type", f"未知基函数 {self.basis_type!r}，可选 {_BASIS_TYPES}")
        if self.rbf_shape not in _RBF_SHAPES:
            problem("rbf_shape", f"未知基函数形状参数 {self.rbf_shape!r}，可选 {_RBF_SHAPES}")
        if self.bayes_method not in _BAYES_METHODS:
            problem("bayes_method", f"未知贝叶斯方法 {self.bayes_method!r}，可选 {_BAYES_METHODS}")

        allowed_ci = _CI_METHODS.get(self.mode, ())
        if self.ci_method not in allowed_ci:
            problem("ci_method", f"模式 {self.mode!r} 下不可用的置信区间方法 {self.ci_method!r}，可选 {allowed_ci}")

        if not (5 <= int(self.density) <= 100):
            problem("density", f"网格密度须在 5~100 之间，当前 {self.density}")
        if float(self.tau_ext) <= 1.0:
            problem("tau_ext", f"tau 扩展倍数须大于 1，当前 {self.tau_ext}")
        if not (0.0 <= float(self.sparsity_alpha) <= 1.0):
            problem("sparsity_alpha", f"须在 0~1 之间，当前 {self.sparsity_alpha}")
        if float(self.rbf_val) <= 0:
            problem("rbf_val", f"须为正数，当前 {self.rbf_val}")
        if float(self.lam_manual) <= 0:
            problem("lam_manual", f"须为正数，当前 {self.lam_manual}")
        if float(self.tau_diff) <= 0:
            problem("tau_diff", f"扩散时间常数须为正数，当前 {self.tau_diff}")
        if int(self.ard_max_iter) < 1:
            problem("ard_max_iter", f"迭代次数须 >= 1，当前 {self.ard_max_iter}")
        if float(self.ard_tol) <= 0:
            problem("ard_tol", f"收敛容差须为正数，当前 {self.ard_tol}")

        if float(self.f_min) < 0:
            problem("f_min", f"不能为负，当前 {self.f_min}")
        if float(self.f_max) <= float(self.f_min):
            problem("f_min", f"频段无效：f_min={self.f_min:g} Hz 不小于 f_max={self.f_max:g} Hz")

        if self.noise_model not in _NOISE_MODELS:
            problem("noise_model", f"未知噪声模型 {self.noise_model!r}，可选 {_NOISE_MODELS}")
        if not (float(self.huber_k) > 0):
            problem("huber_k", f"Huber 阈值必须为正，当前 {self.huber_k}")
        if float(self.area_cm2) < 0:
            problem("area_cm2", f"电极面积不能为负，当前 {self.area_cm2}")
        if self.peak_model not in _PEAK_MODELS:
            problem("peak_model", f"未知峰形模型 {self.peak_model!r}，可选 {_PEAK_MODELS}")
        if self.peak_n_selection not in _PEAK_N_SELECTION:
            problem("peak_n_selection", f"未知峰数选择方式 {self.peak_n_selection!r}，可选 {_PEAK_N_SELECTION}")

        if self.peak_deconv_enabled:
            taus = tuple(self.peak_tau_positions or ())
            if not taus:
                problem("peak_tau_positions", "已启用分峰追踪但没有给出峰位时间常数")
            elif any((not math.isfinite(float(t))) or float(t) <= 0 for t in taus):
                problem("peak_tau_positions", f"峰位时间常数必须为正数，当前 {taus}")

        return problems

    def require_valid(self):
        """校验不通过则抛出 ConfigError；通过则返回自身（便于链式使用）。"""
        problems = self.validate()
        if problems:
            raise ConfigError("参数校验未通过：\n  - " + "\n  - ".join(problems))
        return self

    def replace(self, **changes) -> "DRTConfig":
        return replace(self, **changes)

    def to_dict(self) -> dict:
        """模型字段字典（供配置差异比较、会话记录等只读用途）。"""
        return {name: getattr(self, name) for name, _key, _kind in _FIELDS}

    # ------------------------------------------------------------ 序列化
    def to_text(self) -> str:
        lines = [
            "# ========================================================",
            "# DRT Inversion Configuration (exported by DRTexpress)",
            f"# Schema_Version = {SCHEMA_VERSION}  请勿手工删除该字段",
            "# ========================================================",
            "",
            "[Core_Parameters]",
            f"Schema_Version = {SCHEMA_VERSION}",
        ]
        for name, key, _ in _FIELDS:
            if name == "peak_tau_positions":
                continue  # 放到分峰小节里，保持与既有模板的版式一致
            lines.append(f"{key} = {_format_value(getattr(self, name))}")

        lines += [
            "",
            "[Peak_Deconvolution]",
            f"Peak_Deconv_Enabled = {_format_value(self.peak_deconv_enabled)}",
            f"Num_Peaks = {len(self.peak_tau_positions or ())}",
            "Peak_Tau_Positions = "
            + ", ".join(repr(float(t)) for t in (self.peak_tau_positions or ())),
        ]
        return "\n".join(lines) + "\n"

    @classmethod
    def from_text(cls, text: str) -> "DRTConfig":
        entries = _parse_entries(text)

        if "Schema_Version" not in entries:
            raise ConfigError(
                "模板缺少 Schema_Version 字段：这多半是旧版本导出的 *_Parameters.txt。"
                "旧模板没有记录完整的模型参数（例如 Use_Diff_Model），无法安全继承。"
                "请在本平台单谱模块重新导出模板后再载入。"
            )
        version = entries["Schema_Version"]
        if str(version) != str(SCHEMA_VERSION):
            raise ConfigError(
                f"模板版本不匹配：文件为 Schema_Version = {version}，当前程序支持 {SCHEMA_VERSION}。"
                "请用当前版本重新导出模板。"
            )

        unknown = sorted(set(entries) - set(_FIELD_BY_KEY) - {"Schema_Version", "Num_Peaks"})
        if unknown:
            hints = []
            for key in unknown:
                close = [k for k in _FIELD_BY_KEY if k.lower() == key.lower()]
                hints.append(f"{key}（是否想写 {close[0]}？）" if close else key)
            raise ConfigError("模板含无法识别的键名：" + "，".join(hints))

        missing = [key for key in _FIELD_BY_KEY if key not in entries]
        if missing:
            raise ConfigError(
                "模板缺少必要的模型字段：" + "，".join(missing)
                + "。请用当前版本重新导出模板（不要手工删减字段）。"
            )

        kwargs = {}
        for name, key, kind in _FIELDS:
            kwargs[name] = _parse_value(key, entries[key], kind)

        return cls(**kwargs).require_valid()

    def to_file(self, path):
        path = str(path)
        parent = os.path.dirname(os.path.abspath(path))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.to_text())
        return path

    @classmethod
    def from_file(cls, path) -> "DRTConfig":
        with open(str(path), "r", encoding="utf-8", errors="ignore") as handle:
            return cls.from_text(handle.read())


# ------------------------------------------------------------------ 内部工具
def _format_value(value) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        # repr 给出最短可往返表示：早先用 :g（6 位有效数字），
        # f_max=123456.7 写读一遍就变成 123457.0，模板不能精确复现配置
        return repr(float(value))
    if isinstance(value, tuple):
        return ", ".join(repr(float(v)) for v in value)
    return str(value)


def _parse_entries(text: str) -> dict:
    entries = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "%", "[")):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        entries[key.strip()] = value.strip()
    return entries


def _parse_value(key: str, raw: str, kind):
    try:
        if kind is bool:
            lowered = raw.lower()
            if lowered in _BOOL_TRUE:
                return True
            if lowered in _BOOL_FALSE:
                return False
            raise ValueError(f"无法识别为布尔值: {raw!r}")
        if kind is int:
            return int(float(raw))
        if kind is float:
            return float(raw)
        if kind is tuple:
            return tuple(float(part) for part in raw.split(",") if part.strip())
        return raw
    except ValueError as exc:
        raise ConfigError(f"{key}: 取值 {raw!r} 无法解析为 {kind.__name__}（{exc}）") from exc
