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
class DRTDataState:
    """存储电化学实验的原始数据、拟合曲线及 DRT 倒置计算结果"""
    freq: Optional[np.ndarray] = None
    Z_exp: Optional[np.ndarray] = None
    tau_vec: Optional[np.ndarray] = None
    
    gamma: Optional[np.ndarray] = None
    gamma_lower: Optional[np.ndarray] = None
    gamma_upper: Optional[np.ndarray] = None
    Z_fit: Optional[np.ndarray] = None
    R_inf: float = 0.0
    L_0: float = 0.0
    C_inv: float = 0.0
    
    KK_res_re: Optional[np.ndarray] = None
    KK_res_im: Optional[np.ndarray] = None
    
    peak_params: Optional[np.ndarray] = None
    gamma_peaks: Optional[np.ndarray] = None
    gamma_peak_sum: Optional[np.ndarray] = None
    
    def is_loaded(self) -> bool:
        return self.freq is not None and self.Z_exp is not None
        
    def clear_results(self):
        self.gamma = None
        self.Z_fit = None
        self.gamma_peaks = None
        self.gamma_peak_sum = None