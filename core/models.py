# core/models.py
import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class DRTParameters:
    """集中管理 UI 传递过来的所有物理、算法及统计学参数"""
    use_L0: bool = True
    use_C0: bool = False
    mode: str = 'Standard DRT'
    framework: str = 'Discrete Regularization'
    data_used: str = 'Combined Re-Im Data'
    
    bayes_method: str = 'Analytical (MAP)'
    ard_max_iter: int = 300
    ard_tol: float = 1e-3
    ard_thresh: float = 10000.0
    bayes_iter: int = 50
    
    reg_kernel: str = 'Elastic Net'
    sparsity_alpha: float = 0.15
    deriv_order: str = '2nd-order'
    use_edge: bool = True  # 新增：控制是否启用 L_bound 边界保护矩阵
    
    basis_auto: bool = True
    basis_type: str = 'Gaussian'
    rbf_shape: str = 'FWHM Coefficient'
    rbf_val: float = 2.0
    
    use_gcv: bool = True
    lam_manual: float = 0.001
    density: int = 20
    tau_ext: float = 1000.0
    
    peak_mode: str = 'Auto Find'
    num_peaks: int = 3
    ci_method: str = 'None'

@dataclass
# core/models.py 对应的 DRTDataState 类

class DRTDataState:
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
        self.KK_res_re = None
        self.KK_res_im = None
        self.gamma_peaks = None
        self.gamma_peak_sum = None
        self.peak_params = None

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
        self.KK_res_re = None
        self.KK_res_im = None
        self.gamma_peaks = None
        self.gamma_peak_sum = None
        self.peak_params = None