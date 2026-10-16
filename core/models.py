# core/models.py
"""界面与计算之间的数据容器。

参数不再放在这里：反演配置的唯一来源是 `core.config.DRTConfig`
（带 schema 版本、校验与模板读写），避免出现第二套会漂移的默认值。
"""

class DRTDataState:
    """一条 EIS 谱及其反演产出（供绘图、导出与下游模块读取）。"""

    def __init__(self):
        self.freq = None
        self.Z_exp = None
        self.tau_vec = None
        self.gamma = None
        self.gamma_lower = None
        self.gamma_upper = None
        self.Z_fit = None
        self.R_inf = None
        self.L_0 = 0.0
        self.C_0 = None
        self.kk_result = None       # Lin-KK 检验结果（core.kk.KKResult）
        self.kk_fit_residual = None  # 实验 vs DRT 拟合残差（若已反演），仅作参考
        self.gamma_peaks = None
        self.gamma_peak_sum = None
        self.peak_params = None
        self.quality = {}   # 反演诊断：r2 / residual_rms / lambda
        self.peaks = {}     # 引擎的分峰追踪结果
        self.robustness = None  # 峰稳健性评估报告（core.robustness.StabilityReport）

    def is_loaded(self) -> bool:
        """检查基础 EIS 阻抗谱数据是否已成功加载"""
        return self.freq is not None and self.Z_exp is not None and len(self.freq) > 0

    def clear_results(self):
        self.tau_vec = None
        self.gamma = None
        self.gamma_lower = None
        self.gamma_upper = None
        self.Z_fit = None
        self.R_inf = None
        self.L_0 = 0.0
        self.C_0 = None
        self.kk_result = None
        self.kk_fit_residual = None
        self.gamma_peaks = None
        self.gamma_peak_sum = None
        self.peak_params = None
        self.quality = {}
        self.peaks = {}
        self.robustness = None
