# modules/components.py
import logging
import warnings

import numpy as np

_LOGGER = logging.getLogger(__name__)
from PyQt6.QtWidgets import (QWidget, QGridLayout, QPushButton, QComboBox, 
                             QCheckBox, QLabel, QHBoxLayout, 
                             QVBoxLayout, QGroupBox, QSpinBox, QDoubleSpinBox, 
                             QLineEdit, QAbstractSpinBox, QInputDialog, QMessageBox,
                             QDialog, QDialogButtonBox)
from PyQt6.QtCore import pyqtSignal, Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from core.config import DRTConfig
from core.config import available_ci_methods, available_noise_models
from core.presets import PresetStore
from core.peaks import PEAK_MODELS, pseudo_voigt_func

PANEL_QSS = """
QCheckBox {
    color: #1F2937;
    font-weight: 500;
    spacing: 6px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1.5px solid #6B7280;
    border-radius: 3px;
    background-color: #FFFFFF;
}
QCheckBox::indicator:hover {
    border-color: #10B981;
}
QCheckBox::indicator:checked {
    background-color: #10B981;
    border: 1.5px solid #059669;
    image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'><path d='M2 6l3 3 5-5' stroke='white' stroke-width='2' fill='none' stroke-linecap='round' stroke-linejoin='round'/></svg>");
}
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {
    padding: 3px 5px;
    border: 1px solid #CBD5E1;
    border-radius: 4px;
    background-color: #FFFFFF;
    color: #0F172A;
}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {
    border: 1.5px solid #10B981;
}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    width: 0px;
    height: 0px;
    border: none;
}
QSpinBox::up-arrow, QSpinBox::down-arrow,
QDoubleSpinBox::up-arrow, QDoubleSpinBox::down-arrow {
    image: none;
}
"""

class ControlPanel(QWidget):
    """单次高级分析的可视化控制面板类"""
    load_requested = pyqtSignal()
    trim_requested = pyqtSignal(float, float)
    run_inversion_requested = pyqtSignal(object)  # 载荷为 DRTConfig
    run_kk_requested = pyqtSignal()
    run_peak_requested = pyqtSignal()
    axis_update_requested = pyqtSignal()
    export_custom_requested = pyqtSignal()
    export_figure_requested = pyqtSignal()
    export_all_requested = pyqtSignal()
    assess_robustness_requested = pyqtSignal()
    preset_applied = pyqtSignal(str)  # 触发自定义多文件选择导出

    def __init__(self):
        super().__init__()
        self.setStyleSheet(PANEL_QSS)
        self._init_ui()
        self._remove_spin_buttons()
        self._connect_signals()
        self._toggle_dynamic_ui()

    def _remove_spin_buttons(self):
        for spin in self.findChildren((QSpinBox, QDoubleSpinBox)):
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.btn_load = QPushButton("📂 1. Load EIS Data")
        self.btn_load.setMinimumHeight(35)
        self.btn_load.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(self.btn_load)

        # 频段裁剪组
        # 频段裁剪收成一个按钮 + 弹窗（与其他两组一致）；按钮文字直接显示当前频段，
        # 不必打开窗口也知道现在用的是哪一段。
        self.btn_trim_range = QPushButton("✂️ Trim: —")
        self.btn_trim_range.setToolTip("按 f Min / f Max 裁剪频段（影响拟合使用的频点）")
        self.btn_trim_range.clicked.connect(self._open_trim_dialog)
        layout.addWidget(self.btn_trim_range)

        self._trim_dialog = QDialog(self)
        self._trim_dialog.setWindowTitle("Frequency Range Trimming")
        lay_trim = QVBoxLayout(self._trim_dialog)

        hb_trim = QHBoxLayout()
        hb_trim.addWidget(QLabel("f Min (Hz):"))
        self.spin_f_min = QDoubleSpinBox()
        self.spin_f_min.setRange(1e-5, 1e7); self.spin_f_min.setValue(0.01); self.spin_f_min.setDecimals(4)
        self.spin_f_min.setMinimumWidth(120)
        hb_trim.addWidget(self.spin_f_min)
        hb_trim.addStretch(1)
        lay_trim.addLayout(hb_trim)

        hb_trim2 = QHBoxLayout()
        hb_trim2.addWidget(QLabel("f Max (Hz):"))
        self.spin_f_max = QDoubleSpinBox()
        self.spin_f_max.setRange(1e-5, 1e7); self.spin_f_max.setValue(100000.0); self.spin_f_max.setDecimals(1)
        self.spin_f_max.setMinimumWidth(120)
        hb_trim2.addWidget(self.spin_f_max)
        hb_trim2.addStretch(1)
        lay_trim.addLayout(hb_trim2)

        self.btn_apply_trim = QPushButton("✂️ Apply Frequency Trimming")
        self.btn_apply_trim.setStyleSheet("background-color: #ECEFF4; color: #2E3440; font-weight: bold;")
        self.btn_apply_trim.clicked.connect(self._apply_trim)
        lay_trim.addWidget(self.btn_apply_trim)

        buttons_trim = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons_trim.rejected.connect(self._trim_dialog.reject)
        buttons_trim.clicked.connect(lambda _: self._trim_dialog.accept())
        lay_trim.addWidget(buttons_trim)

        for _spin in (self.spin_f_min, self.spin_f_max):
            _spin.valueChanged.connect(self._refresh_trim_button)
        self._refresh_trim_button()   # 初始文字就显示当前频段



        # 物理与算法配置
        grp_params = QGroupBox("Core Configuration")
        grid = QGridLayout(grp_params)
        grid.setContentsMargins(6, 8, 6, 8)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        row = 0
        # 三个"拟合哪些元件"的开关合并成一个按钮 + 弹窗：
        # 一行三个复选框会把左栏挤满（控件区宽度问题），而它们用得没那么频繁。
        self.btn_fit_elements = QPushButton("🧩 Fit: none")   # 初始未勾选任何元件
        self.btn_fit_elements.setToolTip("选择要拟合的寄生/扩散元件：L0 电感、C0 电容、FLW 扩散")
        self.btn_fit_elements.clicked.connect(self._open_fit_elements)
        grid.addWidget(self.btn_fit_elements, row, 0, 1, 2); row += 1

        self._fit_dialog = QDialog(self)
        self._fit_dialog.setWindowTitle("Fit Elements")
        lay_fit = QVBoxLayout(self._fit_dialog)
        self.cb_L0 = QCheckBox("Fit Inductance (L0)")
        self.cb_C0 = QCheckBox("Fit Capacitance (C0)")
        self.cb_diff = QCheckBox("Fit Diffusion (Finite-Length Warburg)")
        self.cb_diff.setToolTip("勾选后加入显式有限层 Warburg 基底；该开关会写进导出的模板并被批量模块继承")
        for box in (self.cb_L0, self.cb_C0, self.cb_diff):
            lay_fit.addWidget(box)
            box.toggled.connect(self._refresh_fit_elements_button)
        lay_fit.addWidget(QLabel("L0 拟合串联电感、C0 拟合串联电容、FLW 拟合有限层扩散；"
                                 "三者都会写进导出模板并被批量模块继承。"))
        buttons_fit = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons_fit.rejected.connect(self._fit_dialog.reject)
        buttons_fit.clicked.connect(lambda _: self._fit_dialog.accept())
        lay_fit.addWidget(buttons_fit)

        grid.addWidget(QLabel("<b>Global Mode:</b>"), row, 0)
        self.dd_mode = QComboBox(); self.dd_mode.addItems(['Standard DRT', 'Bayesian DRT'])
        grid.addWidget(self.dd_mode, row, 1); row += 1

        lbl_fw = QLabel("<b>Framework:</b>"); lbl_fw.setStyleSheet("color: #A0152E;")
        grid.addWidget(lbl_fw, row, 0)
        self.dd_fw = QComboBox(); self.dd_fw.addItems(['Discrete Regularization', 'Basis Functions'])
        grid.addWidget(self.dd_fw, row, 1); row += 1

        grid.addWidget(QLabel("<b>Data Source:</b>"), row, 0)
        self.dd_data = QComboBox(); self.dd_data.addItems(['Combined Re-Im Data', 'Re Data', 'Im Data'])
        grid.addWidget(self.dd_data, row, 1); row += 1

        self.lbl_bayes_method = QLabel("<b>Bayesian Method:</b>")
        self.lbl_bayes_method.setStyleSheet("color: purple;")
        grid.addWidget(self.lbl_bayes_method, row, 0)
        self.dd_bayes_method = QComboBox()
        self.dd_bayes_method.addItems(['Analytical (MAP)', 'ARD Regression (Sklearn)'])
        grid.addWidget(self.dd_bayes_method, row, 1); row += 1

        self.wg_ard_params = QWidget()
        hb_ard = QHBoxLayout(self.wg_ard_params); hb_ard.setContentsMargins(0, 0, 0, 0); hb_ard.setSpacing(4)
        hb_ard.addWidget(QLabel("Max Iter:"))
        self.spin_ard_iter = QSpinBox(); self.spin_ard_iter.setRange(10, 1000); self.spin_ard_iter.setValue(300); self.spin_ard_iter.setMaximumWidth(55)
        hb_ard.addWidget(self.spin_ard_iter)
        hb_ard.addWidget(QLabel("Tol:"))
        self.spin_ard_tol = QDoubleSpinBox(); self.spin_ard_tol.setDecimals(4); self.spin_ard_tol.setValue(0.001); self.spin_ard_tol.setMaximumWidth(60)
        hb_ard.addWidget(self.spin_ard_tol)
        grid.addWidget(self.wg_ard_params, row, 0, 1, 2); row += 1

        self.wg_reg_kernel = QWidget()
        hb_rk = QHBoxLayout(self.wg_reg_kernel); hb_rk.setContentsMargins(0, 0, 0, 0); hb_rk.setSpacing(4)
        lbl_ra = QLabel("Reg. Kernel:"); lbl_ra.setStyleSheet("color: #0072BD;")
        self.dd_kernel = QComboBox(); self.dd_kernel.addItems(['Elastic Net', 'Standard L2', 'TV Regularization'])
        hb_rk.addWidget(lbl_ra); hb_rk.addWidget(self.dd_kernel)
        grid.addWidget(self.wg_reg_kernel, row, 0, 1, 2); row += 1

        self.wg_reg_params = QWidget()
        hb_rp = QHBoxLayout(self.wg_reg_params); hb_rp.setContentsMargins(0, 0, 0, 0); hb_rp.setSpacing(4)
        hb_rp.addWidget(QLabel("α:"))
        self.spin_alpha = QDoubleSpinBox(); self.spin_alpha.setRange(0.0, 1.0); self.spin_alpha.setValue(0.15); self.spin_alpha.setMaximumWidth(50)
        hb_rp.addWidget(self.spin_alpha)
        hb_rp.addWidget(QLabel("Deriv:"))
        self.dd_deriv = QComboBox(); self.dd_deriv.addItems(['1st-order', '2nd-order']); self.dd_deriv.setCurrentText('2nd-order'); self.dd_deriv.setMaximumWidth(85)
        hb_rp.addWidget(self.dd_deriv)
        
        self.cb_edge = QCheckBox("Edge")
        self.cb_edge.setToolTip("Edge Protection")
        self.cb_edge.setChecked(True)
        hb_rp.addWidget(self.cb_edge)
        grid.addWidget(self.wg_reg_params, row, 0, 1, 2); row += 1

        self.wg_basis_select = QWidget()
        hb_bs = QHBoxLayout(self.wg_basis_select); hb_bs.setContentsMargins(0, 0, 0, 0); hb_bs.setSpacing(4)
        # 说明：原 "Auto Basis" 勾选框从未参与任何计算（只被搬运进参数文件），已移除；
        # 基函数形状由 dd_rbf_shape + spin_rbf_val 完整决定。
        self.dd_basis = QComboBox(); self.dd_basis.addItems(['Gaussian', 'C4 Matern', 'C2 Matern', 'B-Splines', 'Piecewise Linear'])
        hb_bs.addWidget(QLabel("Basis:")); hb_bs.addWidget(self.dd_basis)
        grid.addWidget(self.wg_basis_select, row, 0, 1, 2); row += 1

        self.wg_rbf_shape = QWidget()
        hb_rbf = QHBoxLayout(self.wg_rbf_shape); hb_rbf.setContentsMargins(0, 0, 0, 0); hb_rbf.setSpacing(4)
        hb_rbf.addWidget(QLabel("RBF Shape:"))
        self.dd_rbf_shape = QComboBox(); self.dd_rbf_shape.addItems(['FWHM Coefficient', 'Shape Factor'])
        self.spin_rbf_val = QDoubleSpinBox(); self.spin_rbf_val.setValue(2.0); self.spin_rbf_val.setMaximumWidth(50)
        hb_rbf.addWidget(self.dd_rbf_shape); hb_rbf.addWidget(self.spin_rbf_val)
        grid.addWidget(self.wg_rbf_shape, row, 0, 1, 2); row += 1

        self.cb_gcv = QCheckBox("Enable GCV (auto λ)"); self.cb_gcv.setChecked(True)
        grid.addWidget(self.cb_gcv, row, 0, 1, 2); row += 1

        grid.addWidget(QLabel("Manual λ:"), row, 0)
        self.spin_lam = QDoubleSpinBox(); self.spin_lam.setDecimals(6); self.spin_lam.setRange(1e-7, 10.0); self.spin_lam.setValue(0.001); self.spin_lam.setEnabled(False)
        grid.addWidget(self.spin_lam, row, 1); row += 1

        hb_grid = QHBoxLayout(); hb_grid.setSpacing(4)
        hb_grid.addWidget(QLabel("Grid Density:"))
        self.spin_density = QSpinBox(); self.spin_density.setRange(5, 100); self.spin_density.setValue(20); self.spin_density.setMaximumWidth(50)
        hb_grid.addWidget(self.spin_density)
        hb_grid.addWidget(QLabel("Tau Ext:"))
        self.spin_tau_ext = QDoubleSpinBox(); self.spin_tau_ext.setRange(10, 10000); self.spin_tau_ext.setValue(1000); self.spin_tau_ext.setMaximumWidth(60)
        hb_grid.addWidget(self.spin_tau_ext)
        grid.addLayout(hb_grid, row, 0, 1, 2); row += 1
        
        # 横纵轴范围也合并成一个按钮 + 弹窗（同样是左栏宽度与使用频率的考虑）
        self.btn_axes = QPushButton("📐 Axes: auto")
        self.btn_axes.setToolTip("设置绘图范围：横轴 log10 范围与纵轴范围")
        self.btn_axes.clicked.connect(self._open_axes)
        grid.addWidget(self.btn_axes, row, 0, 1, 2); row += 1

        self._axes_dialog = QDialog(self)
        self._axes_dialog.setWindowTitle("Plot Display Range")
        lay_axes = QVBoxLayout(self._axes_dialog)
        self.cb_manual_axis = QCheckBox("Enable Manual Axes")
        lay_axes.addWidget(self.cb_manual_axis)

        self.wg_axes = QWidget()
        grid_ax = QGridLayout(self.wg_axes)
        grid_ax.setContentsMargins(0, 0, 0, 0)
        grid_ax.setSpacing(4)

        grid_ax.addWidget(QLabel("X(Log):"), 0, 0)
        self.spin_x_min = QDoubleSpinBox(); self.spin_x_min.setRange(-15, 15); self.spin_x_min.setValue(-5); self.spin_x_min.setMaximumWidth(70)
        self.spin_x_max = QDoubleSpinBox(); self.spin_x_max.setRange(-15, 15); self.spin_x_max.setValue(2); self.spin_x_max.setMaximumWidth(70)
        grid_ax.addWidget(self.spin_x_min, 0, 1)
        grid_ax.addWidget(QLabel("~"), 0, 2)
        grid_ax.addWidget(self.spin_x_max, 0, 3)

        grid_ax.addWidget(QLabel("Y Range:"), 1, 0)
        self.spin_y_min = QDoubleSpinBox(); self.spin_y_min.setRange(-1000, 1000); self.spin_y_min.setValue(0); self.spin_y_min.setMaximumWidth(70)
        self.spin_y_max = QDoubleSpinBox(); self.spin_y_max.setRange(-1000, 1000); self.spin_y_max.setValue(50); self.spin_y_max.setMaximumWidth(70)
        grid_ax.addWidget(self.spin_y_min, 1, 1)
        grid_ax.addWidget(QLabel("~"), 1, 2)
        grid_ax.addWidget(self.spin_y_max, 1, 3)

        lay_axes.addWidget(self.wg_axes)
        lay_axes.addWidget(QLabel("横轴按 log10 取值（例如 -5 表示 1e-5），纵轴为线性范围。"))
        buttons_axes = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons_axes.rejected.connect(self._axes_dialog.reject)
        buttons_axes.clicked.connect(lambda _: self._axes_dialog.accept())
        lay_axes.addWidget(buttons_axes)
        self.wg_axes.setEnabled(False)

        grid.addWidget(QLabel("<b>Confidence Interval:</b>"), row, 0)
        self.dd_ci = QComboBox() 
        grid.addWidget(self.dd_ci, row, 1); row += 1

        layout.addWidget(grp_params)

        self.btn_run_inv = QPushButton("⚡ 2. Run Global Inversion")
        self.btn_run_inv.setStyleSheet("background-color: #0072BD; color: white; font-weight: bold;")
        self.btn_run_inv.setMinimumHeight(38); self.btn_run_inv.setEnabled(False)
        layout.addWidget(self.btn_run_inv)

        self.btn_run_kk = QPushButton("🛡️ 2.1 K-K Check")
        self.btn_run_kk.setStyleSheet("background-color: #7A7A7A; color: white; font-weight: bold;")
        self.btn_run_kk.setMinimumHeight(30); self.btn_run_kk.setEnabled(False)
        layout.addWidget(self.btn_run_kk)

        # 峰解卷积的**参数**收进一个弹窗按钮；"Run Peak Fit" 是动作、留在面板上。
        # 弹窗里仍用 4 列网格，但那是弹窗自己的宽度，不再挤占左栏。
        self.btn_peak_settings = QPushButton("⚙️ Peak Settings")
        self.btn_peak_settings.setToolTip("峰解卷积参数：拟合模式 / 峰数 / 峰形 / 噪声模型 / 预设")
        self.btn_peak_settings.clicked.connect(self._open_peak_dialog)
        layout.addWidget(self.btn_peak_settings)

        self._peak_dialog = QDialog(self)
        self._peak_dialog.setWindowTitle("Peak Deconvolution Settings")
        peak_layout = QGridLayout(self._peak_dialog)
        peak_layout.setContentsMargins(8, 8, 8, 8)
        peak_layout.setSpacing(6)

        peak_layout.addWidget(QLabel("Fit Mode:"), 0, 0)
        self.dd_peak_mode = QComboBox(); self.dd_peak_mode.addItems(['Auto Find', 'Manual Init'])
        peak_layout.addWidget(self.dd_peak_mode, 0, 1)

        self.lbl_peak_num = QLabel("Num Peaks:")
        peak_layout.addWidget(self.lbl_peak_num, 0, 2)

        self.spin_peaks = QSpinBox(); self.spin_peaks.setRange(1, 20); self.spin_peaks.setValue(3)
        self.spin_peaks.setMinimumWidth(70)
        peak_layout.addWidget(self.spin_peaks, 0, 3)

        # 参数预设：一键套用常见场景的起点参数（内置 + 用户自定义）
        peak_layout.addWidget(QLabel("Preset:"), 3, 0)
        self.preset_store = PresetStore()
        self.dd_preset = QComboBox()
        self.dd_preset.addItem("— 选择预设 —")
        self._reload_presets()
        self.dd_preset.currentTextChanged.connect(self._apply_selected_preset)
        peak_layout.addWidget(self.dd_preset, 3, 1)

        self.btn_save_preset = QPushButton("💾 Save Preset")
        self.btn_save_preset.setToolTip("把当前面板上的参数存成预设（存在用户目录，可复用）")
        self.btn_save_preset.clicked.connect(self._save_preset)
        peak_layout.addWidget(self.btn_save_preset, 3, 2, 1, 2)

        # 噪声模型：默认等方差高斯；Huber 对坏频点降权（EIS 里常有一两个跳点）
        peak_layout.addWidget(QLabel("Noise Model:"), 2, 0)
        self.dd_noise_model = QComboBox(); self.dd_noise_model.addItems(list(available_noise_models()))
        self.dd_noise_model.setToolTip(
            "Gaussian：等方差假设（默认）；Huber (robust)：对残差大的频点降权，抑制坏点影响"
        )
        peak_layout.addWidget(self.dd_noise_model, 2, 1)

        peak_layout.addWidget(QLabel("Huber k:"), 2, 2)
        self.spin_huber_k = QDoubleSpinBox()
        self.spin_huber_k.setRange(0.5, 5.0); self.spin_huber_k.setSingleStep(0.05)
        self.spin_huber_k.setDecimals(3); self.spin_huber_k.setValue(1.345)
        self.spin_huber_k.setMinimumWidth(70)
        self.spin_huber_k.setToolTip("Huber 阈值（以 MAD 尺度为单位）；1.345 对应高斯下 95% 效率")
        peak_layout.addWidget(self.spin_huber_k, 2, 3)

        # 峰形模型：默认沿用经验伪 Voigt，ZARC（Cole-Cole）为可选的物理核
        peak_layout.addWidget(QLabel("Peak Shape:"), 1, 0)
        self.dd_peak_model = QComboBox(); self.dd_peak_model.addItems(list(PEAK_MODELS))
        self.dd_peak_model.setToolTip(
            "Pseudo-Voigt：经验峰形（默认）；ZARC (Cole-Cole)：物理核，峰面积即该支路电阻 R"
        )
        peak_layout.addWidget(self.dd_peak_model, 1, 1)

        peak_layout.addWidget(QLabel("Peak Count:"), 1, 2)
        self.dd_peak_count = QComboBox(); self.dd_peak_count.addItems(['Manual', 'Auto (BIC)'])
        self.dd_peak_count.setToolTip("Auto (BIC) 会按 BIC 在 1~N 之间自动选择峰数，并在日志给出对照表")
        peak_layout.addWidget(self.dd_peak_count, 1, 3)

        self.lbl_manual_tau = QLabel("Init Taus:"); self.lbl_manual_tau.setVisible(False)
        peak_layout.addWidget(self.lbl_manual_tau, 4, 0)

        self.edit_manual_tau = QLineEdit("0.001, 0.1, 2"); self.edit_manual_tau.setVisible(False)
        peak_layout.addWidget(self.edit_manual_tau, 4, 1, 1, 3)

        buttons_peak = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons_peak.rejected.connect(self._peak_dialog.reject)
        buttons_peak.clicked.connect(lambda _: self._peak_dialog.accept())
        peak_layout.addWidget(buttons_peak, 5, 0, 1, 4)

        # 参数变化时刷新按钮上的摘要
        for _signal_owner, _signal_name in (
            (self.dd_peak_mode, "currentTextChanged"),
            (self.dd_peak_model, "currentTextChanged"),
            (self.dd_peak_count, "currentTextChanged"),
            (self.dd_noise_model, "currentTextChanged"),
            (self.spin_peaks, "valueChanged"),
        ):
            getattr(_signal_owner, _signal_name).connect(self._refresh_peak_button)

        self.btn_run_peak = QPushButton("🏔️ 3. Peak Fit")
        self.btn_run_peak.setStyleSheet("background-color: #D95319; color: white; font-weight: bold;")
        self.btn_run_peak.setMinimumHeight(32); self.btn_run_peak.setEnabled(False)
        layout.addWidget(self.btn_run_peak)
        self._refresh_peak_button()   # 峰参数创建后再刷新按钮摘要

        # 核心导出按钮：弹出多文件勾选导出框
        self.btn_export_custom = QPushButton("📦 Export Result Files...")
        self.btn_export_custom.setStyleSheet("background-color: #2E7D32; color: white; font-weight: bold; padding: 8px; font-size: 13px;")
        self.btn_export_custom.setEnabled(False)
        layout.addWidget(self.btn_export_custom)

        # 峰稳健性评估：把 λ 与频段扰动一圈，判断哪些峰经得起扰动（消灭假峰）
        self.btn_assess_robustness = QPushButton("🔍 Assess Robustness")
        self.btn_assess_robustness.setStyleSheet("background-color: #00695C; color: white; font-weight: bold; padding: 6px; font-size: 12px;")
        self.btn_assess_robustness.setToolTip(
            "在 λ 与频段扰动网格上重跑反演，标出经不起扰动的峰（约 3~5 秒）"
        )
        self.btn_assess_robustness.setEnabled(False)
        layout.addWidget(self.btn_assess_robustness)

        # 矢量图导出：投稿/报告通常需要 SVG/PDF 或高分辨率 PNG
        self.btn_export_all = QPushButton("🗂️ Export All Views")
        self.btn_export_all.setStyleSheet("background-color: #37474F; color: white; font-weight: bold; padding: 6px; font-size: 12px;")
        self.btn_export_all.setToolTip("把 Nyquist / DRT / 分峰 / K-K 各视图导出为一套矢量图（缺数据的视图会跳过）")
        self.btn_export_all.setEnabled(False)
        layout.addWidget(self.btn_export_all)

        self.btn_export_figure = QPushButton("🖼️ Export Figure")
        self.btn_export_figure.setStyleSheet("background-color: #455A64; color: white; font-weight: bold; padding: 6px; font-size: 12px;")
        self.btn_export_figure.setEnabled(False)
        layout.addWidget(self.btn_export_figure)

        # 说明：原先这里还有一个只写不改的 QTextEdit（"Platform initialized"），
        # 从未被任何代码写入；真实日志统一走 log_ready 信号显示在左侧平台日志。
        
    def _connect_signals(self):
        self.cb_gcv.toggled.connect(lambda checked: self.spin_lam.setEnabled(not checked))
        self.dd_mode.currentTextChanged.connect(self._toggle_dynamic_ui)
        self.dd_fw.currentTextChanged.connect(self._toggle_dynamic_ui)
        self.dd_bayes_method.currentTextChanged.connect(self._toggle_dynamic_ui)
        self.dd_peak_mode.currentTextChanged.connect(self._toggle_peak_mode)
        
        self.cb_manual_axis.toggled.connect(self.wg_axes.setEnabled)
        self.cb_manual_axis.toggled.connect(self.axis_update_requested.emit)
        self.cb_manual_axis.toggled.connect(self._refresh_axes_button)
        for _spin in (self.spin_x_min, self.spin_x_max, self.spin_y_min, self.spin_y_max):
            _spin.valueChanged.connect(self._refresh_axes_button)
        self.spin_x_min.valueChanged.connect(self.axis_update_requested.emit)
        self.spin_x_max.valueChanged.connect(self.axis_update_requested.emit)
        self.spin_y_min.valueChanged.connect(self.axis_update_requested.emit)
        self.spin_y_max.valueChanged.connect(self.axis_update_requested.emit)
        self.dd_ci.currentTextChanged.connect(self.axis_update_requested.emit)
        
        self.btn_load.clicked.connect(self.load_requested.emit)
        self.btn_run_inv.clicked.connect(self._emit_params)
        self.btn_run_kk.clicked.connect(self.run_kk_requested.emit)
        self.btn_run_peak.clicked.connect(self.run_peak_requested.emit)
        self.btn_assess_robustness.clicked.connect(self.assess_robustness_requested.emit)
        self.btn_export_custom.clicked.connect(self.export_custom_requested.emit)
        self.btn_export_figure.clicked.connect(self.export_figure_requested.emit)
        self.btn_export_all.clicked.connect(self.export_all_requested.emit)

    def _toggle_dynamic_ui(self):
        mode = self.dd_mode.currentText()
        fw = self.dd_fw.currentText()
        bayes_method = self.dd_bayes_method.currentText()

        is_standard = (mode == 'Standard DRT')
        is_bayesian = (mode == 'Bayesian DRT')
        
        if is_bayesian:
            self.dd_fw.setCurrentText('Discrete Regularization')
            self.dd_fw.setEnabled(False)
        else:
            self.dd_fw.setEnabled(True)
            
        self.lbl_bayes_method.setVisible(is_bayesian); self.dd_bayes_method.setVisible(is_bayesian)
        self.wg_ard_params.setVisible(is_bayesian and bayes_method == 'ARD Regression (Sklearn)')
        
        if is_bayesian and bayes_method == 'ARD Regression (Sklearn)':
            self.cb_gcv.setChecked(True); self.cb_gcv.setEnabled(False)
        else:
            if is_bayesian:
                self.cb_gcv.setEnabled(True)

        is_reg = (fw == 'Discrete Regularization'); is_basis = (fw == 'Basis Functions')
        self.wg_reg_kernel.setVisible(is_reg and is_standard)
        self.wg_reg_params.setVisible(is_reg and is_standard)
        self.wg_basis_select.setVisible(is_basis and is_standard)
        self.wg_rbf_shape.setVisible(is_basis and is_standard)

        self.dd_ci.blockSignals(True)
        current_ci = self.dd_ci.currentText()
        self.dd_ci.clear()
        # 下拉项由 core.config 生成：此前是硬编码列表，结果新增方法后
        # 配置接受、引擎实现，但界面里选不到（冒烟测试发现的真实缺口）。
        options = list(available_ci_methods(mode))
        self.dd_ci.addItems(options)
        if current_ci in options:
            self.dd_ci.setCurrentText(current_ci)
        self.dd_ci.blockSignals(False)

    def _toggle_peak_mode(self, mode: str):
        is_manual = (mode == 'Manual Init')
        self.lbl_peak_num.setVisible(not is_manual); self.spin_peaks.setVisible(not is_manual)
        self.lbl_manual_tau.setVisible(is_manual); self.edit_manual_tau.setVisible(is_manual)

    def sync_peak_params_from_ui(self, taus: list):
        self.dd_peak_mode.setCurrentText('Manual Init')
        taus_str = ", ".join([f"{t:.3e}" for t in taus])
        self.edit_manual_tau.setText(taus_str)
        self.spin_peaks.setValue(len(taus))

    def update_freq_range(self, f_min: float, f_max: float):
        self.spin_f_min.setValue(f_min)
        self.spin_f_max.setValue(f_max)

    def get_axis_config(self) -> dict:
        return {
            'enabled': self.cb_manual_axis.isChecked(),
            'x_min': self.spin_x_min.value(),
            'x_max': self.spin_x_max.value(),
            'y_min': self.spin_y_min.value(),
            'y_max': self.spin_y_max.value()
        }

    # 界面上**有控件**的字段；不在此列的字段（如 peak_deconv_enabled / area_cm2）
    # 由 apply_config() 存进 _preset_overrides，保证"选了预设就整套生效"。
    _UI_FIELDS = (
        "use_L0", "use_C0", "use_diff", "mode", "framework", "data_used", "bayes_method",
        "ard_max_iter", "ard_tol", "reg_kernel", "sparsity_alpha", "deriv_order", "use_edge",
        "basis_type", "rbf_shape", "rbf_val", "use_gcv", "lam_manual", "density", "tau_ext",
        "f_min", "f_max", "ci_method", "peak_model", "peak_n_selection", "noise_model", "huber_k",
    )

    def _refresh_peak_button(self, *_):
        parts = [f"{self.spin_peaks.value()} peaks", self.dd_peak_model.currentText()]
        if self.dd_peak_mode.currentText() == 'Manual Init':
            parts.append("manual init")
        if self.dd_noise_model.currentText() != 'Gaussian':
            parts.append(self.dd_noise_model.currentText())
        self.btn_peak_settings.setText("⚙️ Peaks: " + ", ".join(parts))

    def _open_peak_dialog(self):
        self._refresh_peak_button()
        self._peak_dialog.exec()

    def _refresh_trim_button(self, *_):
        self.btn_trim_range.setText(
            f"✂️ Trim: {self.spin_f_min.value():g}–{self.spin_f_max.value():g} Hz"
        )

    def _open_trim_dialog(self):
        self._refresh_trim_button()
        self._trim_dialog.exec()

    def _apply_trim(self):
        """发出裁剪请求并关闭弹窗（保持原有 trim_requested 语义不变）。"""
        self.trim_requested.emit(self.spin_f_min.value(), self.spin_f_max.value())
        self._trim_dialog.accept()

    def _refresh_fit_elements_button(self, *_):
        chosen = [name for name, box in (("L0", self.cb_L0), ("C0", self.cb_C0),
                                         ("FLW", self.cb_diff)) if box.isChecked()]
        self.btn_fit_elements.setText("🧩 Fit: " + (", ".join(chosen) if chosen else "none"))

    def _open_fit_elements(self):
        self._refresh_fit_elements_button()
        self._fit_dialog.exec()

    def _refresh_axes_button(self, *_):
        if self.cb_manual_axis.isChecked():
            self.btn_axes.setText(
                f"📐 Axes: X {self.spin_x_min.value():g}…{self.spin_x_max.value():g}, "
                f"Y {self.spin_y_min.value():g}…{self.spin_y_max.value():g}"
            )
        else:
            self.btn_axes.setText("📐 Axes: auto")

    def _open_axes(self):
        self._refresh_axes_button()
        self._axes_dialog.exec()

    def _reload_presets(self):
        """重建预设下拉项（内置 + 用户名，同名以用户为准）。"""
        current = self.dd_preset.currentText() if hasattr(self, "dd_preset") else ""
        if hasattr(self, "dd_preset"):
            self.dd_preset.blockSignals(True)
            self.dd_preset.clear()
            self.dd_preset.addItem("— 选择预设 —")
            for preset in self.preset_store.list():
                self.dd_preset.addItem(preset.name)
            self.dd_preset.setCurrentText(current if current else "— 选择预设 —")
            self.dd_preset.blockSignals(False)

    def _apply_selected_preset(self, name: str):
        if not name or name.startswith("—"):
            return
        try:
            preset = self.preset_store.get(name)
        except KeyError:
            return
        self.apply_config(preset.config)
        self.preset_applied.emit(f"已套用预设「{name}」")

    def _save_preset(self):
        """把当前面板参数存成用户预设（同名覆盖）。"""
        name, accepted = QInputDialog.getText(self, "Save Preset", "预设名称:")
        name = (name or "").strip()
        if not accepted or not name:
            return
        config = self.get_config()
        problems = config.validate()
        if problems:
            QMessageBox.critical(self, "Invalid Configuration",
                                 "当前参数未通过校验，未保存：\n• " + "\n• ".join(problems))
            return
        try:
            self.preset_store.save(name, config, "用户自定义")
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", f"保存预设失败：{exc}")
            return
        self._reload_presets()
        self.dd_preset.setCurrentText(name)

    def apply_config(self, config: DRTConfig):
        """把一份配置写回界面控件（get_config 的逆操作）。

        顺序有讲究：先设 mode —— 它会触发 `_toggle_dynamic_ui` 重建"随着模式变化"的下拉项
        （如置信区间方法），随后再设 ci_method 才不会被清空。
        """
        import dataclasses

        self.dd_mode.setCurrentText(config.mode)
        self.dd_fw.setCurrentText(config.framework)
        self.dd_data.setCurrentText(config.data_used)
        self.dd_bayes_method.setCurrentText(config.bayes_method)
        self.cb_L0.setChecked(bool(config.use_L0))
        self.cb_C0.setChecked(bool(config.use_C0))
        self.cb_diff.setChecked(bool(config.use_diff))
        self.dd_kernel.setCurrentText(config.reg_kernel)
        self.dd_deriv.setCurrentText(config.deriv_order)
        self.cb_edge.setChecked(bool(config.use_edge))
        self.dd_basis.setCurrentText(config.basis_type)
        self.dd_rbf_shape.setCurrentText(config.rbf_shape)
        self.cb_gcv.setChecked(bool(config.use_gcv))
        self.dd_ci.setCurrentText(config.ci_method)
        self.dd_peak_model.setCurrentText(config.peak_model)
        self.dd_peak_count.setCurrentText(config.peak_n_selection)
        self.dd_noise_model.setCurrentText(config.noise_model)

        failures = []
        for widget, field, value in (
            (self.spin_ard_iter, "ard_max_iter", config.ard_max_iter),
            (self.spin_ard_tol, "ard_tol", config.ard_tol),
            (self.spin_alpha, "sparsity_alpha", config.sparsity_alpha),
            (self.spin_rbf_val, "rbf_val", config.rbf_val),
            (self.spin_lam, "lam_manual", config.lam_manual),
            (self.spin_density, "density", config.density),
            (self.spin_tau_ext, "tau_ext", config.tau_ext),
            (self.spin_f_min, "f_min", config.f_min),
            (self.spin_f_max, "f_max", config.f_max),
            (self.spin_huber_k, "huber_k", config.huber_k),
        ):
            try:
                # QSpinBox 只接受 int：传 float 会抛 TypeError（这里曾静默吞掉，导致值根本没设上）
                if isinstance(widget, QSpinBox):
                    widget.setValue(int(round(float(value))))
                else:
                    widget.setValue(float(value))
            except Exception as exc:
                failures.append(f"{field}: {type(exc).__name__}: {exc}")

        overrides = {field.name: getattr(config, field.name)
                     for field in dataclasses.fields(config)
                     if field.name not in self._UI_FIELDS}
        self._preset_overrides = overrides

        # 让"随模式变化"的界面刷新一次（会重建置信区间下拉、并可能禁用/强制某些控件），
        # 之后再补设一次易被它覆盖的项。
        self._toggle_dynamic_ui()
        if self.dd_fw.isEnabled():
            self.dd_fw.setCurrentText(config.framework)
        self.dd_ci.setCurrentText(config.ci_method)

        # 3) 如实核对：界面上表达不出来的设置必须报告，而不是让用户以为全部套用了
        applied = self.get_config()
        for field in self._UI_FIELDS:
            wanted, got = getattr(config, field), getattr(applied, field)
            # 频段边界的窄例外：预设给的上限比控件上限更大时，对任何真实数据都等价于"不裁剪"
            # （配置默认 f_max=1e9，而控件上限 1e7）—— 这种情况不该被报成"套用失败"。
            if field == "f_max" and float(wanted) >= float(self.spin_f_max.maximum()) \
                    and float(got) == float(self.spin_f_max.maximum()):
                continue
            if field == "f_min" and float(wanted) <= float(self.spin_f_min.minimum()) \
                    and float(got) == float(self.spin_f_min.minimum()):
                continue
            if isinstance(wanted, float) or isinstance(got, float):
                try:
                    same = abs(float(wanted) - float(got)) <= 1e-12 * max(1.0, abs(float(wanted)))
                except (TypeError, ValueError):
                    same = wanted == got
            else:
                same = wanted == got
            if not same:
                failures.append(f"{field}: 界面无法表示预设值（预设 {wanted!r}，实际 {got!r}）")

        self._apply_failures = failures
        if failures:
            self.preset_applied.emit("⚠️ 预设未完全套用：" + "；".join(failures[:3]))
        else:
            self.preset_applied.emit("")
        self.axis_update_requested.emit()

    def get_config(self) -> DRTConfig:
        """把当前界面状态读成一份反演配置（单谱与批量共用同一份事实来源）。"""
        config = DRTConfig(
            use_L0=self.cb_L0.isChecked(),
            use_C0=self.cb_C0.isChecked(),
            use_diff=self.cb_diff.isChecked(),
            mode=self.dd_mode.currentText(),
            framework=self.dd_fw.currentText(),
            data_used=self.dd_data.currentText(),
            bayes_method=self.dd_bayes_method.currentText(),
            ard_max_iter=self.spin_ard_iter.value(),
            ard_tol=self.spin_ard_tol.value(),
            reg_kernel=self.dd_kernel.currentText(),
            sparsity_alpha=self.spin_alpha.value(),
            deriv_order=self.dd_deriv.currentText(),
            use_edge=self.cb_edge.isChecked(),
            basis_type=self.dd_basis.currentText(),
            rbf_shape=self.dd_rbf_shape.currentText(),
            rbf_val=self.spin_rbf_val.value(),
            use_gcv=self.cb_gcv.isChecked(),
            lam_manual=self.spin_lam.value(),
            density=self.spin_density.value(),
            tau_ext=self.spin_tau_ext.value(),
            f_min=self.spin_f_min.value(),
            f_max=self.spin_f_max.value(),
            ci_method=self.dd_ci.currentText(),
            peak_model=self.dd_peak_model.currentText(),
            peak_n_selection=self.dd_peak_count.currentText(),
            noise_model=self.dd_noise_model.currentText(),
            huber_k=float(self.spin_huber_k.value()),
        )
        # 预设里"界面上没有控件"的字段（界面上的修改优先）
        if getattr(self, "_preset_overrides", None):
            config = config.replace(**self._preset_overrides)
        return config

    def _emit_params(self):
        self.run_inversion_requested.emit(self.get_config())


    def enable_processing(self, state: bool):
        self.btn_run_inv.setEnabled(state)
        # 加载数据后画布上已有 EIS 图，允许直接导出图像
        self.btn_export_figure.setEnabled(state)

    def enable_post_processing(self, state: bool):
        self.btn_run_kk.setEnabled(state)
        self.btn_run_peak.setEnabled(state)
        self.btn_export_custom.setEnabled(state)
        self.btn_export_figure.setEnabled(state)
        self.btn_export_all.setEnabled(state)
        self.btn_assess_robustness.setEnabled(state)


class PlotPanel(QWidget):
    """自适应充满视窗且具备交互式滚轮调宽 (FWHM) 分峰能力的图形画布组件类"""
    peaks_interacted = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.current_data_state = None
        self.current_view_mode = 'Nyquist Plot (EIS Data)'
        self.current_axis_cfg = None

        self.interactive_peaks = []
        self.dragging_peak_idx = None
        self.hover_peak_idx = None

        self._init_ui()
        self._init_events()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.dd_view = QComboBox()
        self.dd_view.addItems([
            'Nyquist Plot (EIS Data)', 'Relaxation Time (DRT)', 'Peak Deconvolution', 
            'Equivalent Circuit (ECM Parameters)',
            'Bode Plot (Mag)', 'Bode Plot (Phase)', 'K-K Validation Residuals',
            "Capacitance Spectroscopy (C'/C'')",
            'Capacitance Distribution (DCT)'
        ])
        self.dd_view.setStyleSheet("font-size: 13px; font-weight: bold; padding: 4px 8px; margin: 4px 6px;")
        layout.addWidget(self.dd_view)

        self.fig = Figure()
        self.fig.subplots_adjust(left=0.08, right=0.96, top=0.96, bottom=0.08)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        self._apply_scientific_grid(is_nyquist=True)

    def _init_events(self):
        self.canvas.mpl_connect('button_press_event', self._on_mouse_press)
        self.canvas.mpl_connect('motion_notify_event', self._on_mouse_motion)
        self.canvas.mpl_connect('button_release_event', self._on_mouse_release)
        self.canvas.mpl_connect('scroll_event', self._on_scroll_wheel)

    def _apply_scientific_grid(self, is_nyquist=False):
        self.fig.subplots_adjust(left=0.08, right=0.96, top=0.96, bottom=0.08)
        if is_nyquist:
            self.ax.set_box_aspect(1)
        else:
            self.ax.set_box_aspect(None)

        self.ax.grid(True, which='major', color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        self.ax.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.2)
        for spine in self.ax.spines.values():
            spine.set_linewidth(1.0)
        self.canvas.draw()

    def _on_mouse_press(self, event):
        if self.current_view_mode != 'Peak Deconvolution' or event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None or event.xdata <= 0:
            return

        click_ln_tau = np.log(event.xdata)
        click_y = event.ydata

        hit_idx = None
        for i, p in enumerate(self.interactive_peaks):
            amp, mu = p[0], p[1]
            tau_val = np.exp(mu)
            dist_x = abs(np.log10(event.xdata) - np.log10(tau_val))
            dist_y = abs(click_y - amp)
            y_span = (self.ax.get_ylim()[1] - self.ax.get_ylim()[0])
            if dist_x < 0.08 and dist_y < (y_span * 0.12):
                hit_idx = i
                break

        if event.button == 3:
            if hit_idx is not None:
                del self.interactive_peaks[hit_idx]
                self.hover_peak_idx = None
                self._update_interactive_deconv()
                self._sync_and_notify()
            return

        if event.button == 1 and hit_idx is not None and not event.key == 'shift':
            self.dragging_peak_idx = hit_idx
            self.hover_peak_idx = hit_idx
            return

        if (event.dblclick or (event.button == 1 and event.key == 'shift')) and hit_idx is None:
            new_mu = click_ln_tau
            new_amp = max(click_y, 5.0)
            new_sigma = 0.5
            new_eta = 0.25
            self.interactive_peaks.append([new_amp, new_mu, new_sigma, new_eta])
            self.hover_peak_idx = len(self.interactive_peaks) - 1
            self._update_interactive_deconv()
            self._sync_and_notify()

    def _on_mouse_motion(self, event):
        if event.inaxes != self.ax or event.xdata is None or event.xdata <= 0:
            return

        if self.dragging_peak_idx is None:
            click_y = event.ydata if event.ydata is not None else 0
            for i, p in enumerate(self.interactive_peaks):
                amp, mu = p[0], p[1]
                tau_val = np.exp(mu)
                dist_x = abs(np.log10(event.xdata) - np.log10(tau_val))
                dist_y = abs(click_y - amp)
                y_span = (self.ax.get_ylim()[1] - self.ax.get_ylim()[0])
                if dist_x < 0.08 and dist_y < (y_span * 0.15):
                    self.hover_peak_idx = i
                    break

        if self.dragging_peak_idx is not None and event.ydata is not None:
            new_mu = np.log(event.xdata)
            new_amp = max(event.ydata, 0.0)
            self.interactive_peaks[self.dragging_peak_idx][0] = new_amp
            self.interactive_peaks[self.dragging_peak_idx][1] = new_mu
            self._render_peak_deconv_view()
            self.canvas.draw_idle()

    def _on_scroll_wheel(self, event):
        if self.current_view_mode != 'Peak Deconvolution' or event.inaxes != self.ax:
            return
        if self.hover_peak_idx is None or self.hover_peak_idx >= len(self.interactive_peaks):
            return

        current_sigma = self.interactive_peaks[self.hover_peak_idx][2]
        step = 0.05 if event.step > 0 else -0.05
        new_sigma = np.clip(current_sigma + step, 0.1, 3.5)
        self.interactive_peaks[self.hover_peak_idx][2] = new_sigma

        self._update_interactive_deconv()
        self.canvas.draw_idle()

    def _on_mouse_release(self, event):
        if self.dragging_peak_idx is not None:
            self.dragging_peak_idx = None
            self._sync_and_notify()

    def _sync_and_notify(self):
        self.interactive_peaks.sort(key=lambda p: p[1])
        active_taus = [float(np.exp(p[1])) for p in self.interactive_peaks]
        self.peaks_interacted.emit(active_taus)

    def _update_interactive_deconv(self):
        self.interactive_peaks.sort(key=lambda p: p[1])
        if self.current_data_state is not None and self.current_data_state.tau_vec is not None:
            tau = self.current_data_state.tau_vec
            ln_tau = np.log(tau)
            num_peaks = len(self.interactive_peaks)
            if num_peaks > 0:
                gamma_peaks = np.zeros((len(tau), num_peaks))
                for i, p in enumerate(self.interactive_peaks):
                    amp, mu, sigma = p[0], p[1], p[2]
                    eta = p[3] if len(p) > 3 else 0.25
                    gamma_peaks[:, i] = pseudo_voigt_func(ln_tau, amp, mu, sigma, eta)
                self.current_data_state.gamma_peaks = gamma_peaks
                self.current_data_state.gamma_peak_sum = np.sum(gamma_peaks, axis=1)
                self.current_data_state.peak_params = np.array(self.interactive_peaks)
            else:
                self.current_data_state.gamma_peaks = None
                self.current_data_state.gamma_peak_sum = None
                self.current_data_state.peak_params = None

        self._render_peak_deconv_view()
        self.canvas.draw()

    def _mark_fragile_peaks(self, data_state):
        """把峰稳健性评估判为"非稳健"的峰标在 DRT 图上。

        报告来自 core.robustness（单谱面板的 Assess Peak Robustness）。图上标注是必要的：
        否则用户看不到"这个峰其实经不起扰动"，只能去翻日志。
        """
        report = getattr(data_state, "robustness", None)
        if report is None:
            return
        fragile = [peak for peak in getattr(report, "peaks", []) if not peak.robust]
        if not fragile:
            return
        tau = np.asarray(data_state.tau_vec, dtype=float)
        gamma = np.asarray(data_state.gamma, dtype=float)
        low, high = float(np.min(tau)), float(np.max(tau))
        plotted = 0
        for peak in fragile:
            if not (low <= peak.tau <= high):
                continue                      # 网格外的峰不画，避免把坐标轴拉爆
            line = self.ax.axvline(peak.tau, color='#D95319', linestyle='--',
                                   linewidth=1.4, alpha=0.85)
            index = int(np.argmin(np.abs(tau - peak.tau)))
            marker, = self.ax.plot([peak.tau], [gamma[index]], marker='x', markersize=8,
                                   markeredgewidth=2.0, color='#D95319')
            if plotted == 0:
                line.set_label(f"Non-robust peak ({len(fragile)})")   # 只在图例里出现一次
            plotted += 1

    def update_plot(self, data_state, view_mode: str, axis_cfg: dict = None):
        self.current_data_state = data_state
        self.current_view_mode = view_mode
        self.current_axis_cfg = axis_cfg

        self.ax.clear()
        is_nyquist = (view_mode == 'Nyquist Plot (EIS Data)')
        self._apply_scientific_grid(is_nyquist=is_nyquist)
        
        if not data_state.is_loaded():
            return

        f = data_state.freq; Z_exp = data_state.Z_exp; Z_fit = data_state.Z_fit
        has_fit = Z_fit is not None

        if is_nyquist:
            self.ax.plot(np.real(Z_exp), -np.imag(Z_exp), 'bo', label='Exp Data', markersize=5)
            x_data = np.real(Z_exp); y_data = -np.imag(Z_exp)
            if has_fit:
                self.ax.plot(np.real(Z_fit), -np.imag(Z_fit), 'k-', linewidth=2.0, label='Fit')
                x_data = np.concatenate([x_data, np.real(Z_fit)])
                y_data = np.concatenate([y_data, -np.imag(Z_fit)])
            
            if axis_cfg and axis_cfg.get('enabled'):
                self.ax.set_xlim(axis_cfg['x_min'], axis_cfg['x_max'])
                self.ax.set_ylim(axis_cfg['y_min'], axis_cfg['y_max'])
            else:
                x_min, x_max = x_data.min(), x_data.max()
                y_min, y_max = y_data.min(), y_data.max()
                max_range = max(x_max - x_min, y_max - y_min) * 1.1 
                x_mid = (x_max + x_min) / 2; y_mid = (y_max + y_min) / 2
                self.ax.set_xlim(x_mid - max_range/2, x_mid + max_range/2)
                self.ax.set_ylim(y_mid - max_range/2, y_mid + max_range/2)
                
            self.ax.set_xlabel("Z' ($\\Omega$)", fontweight='bold')
            self.ax.set_ylabel("-Z'' ($\\Omega$)", fontweight='bold')
            self.ax.legend()
            
        elif view_mode == 'Relaxation Time (DRT)':
            gamma = data_state.gamma
            if gamma is not None:
                if data_state.gamma_lower is not None and not np.array_equal(data_state.gamma_lower, data_state.gamma):
                    self.ax.fill_between(data_state.tau_vec, data_state.gamma_lower, data_state.gamma_upper, 
                                         color='#D9D9FA', alpha=0.6, label='Confidence Interval')
                self.ax.semilogx(data_state.tau_vec, gamma, 'k-', linewidth=2.0, label='DRT Profile')
                self._mark_fragile_peaks(data_state)
                self.ax.set_xlabel("$\\tau$ (s)", fontweight='bold')
                self.ax.set_ylabel("$\\gamma(\\ln \\tau)$ ($\\Omega$)", fontweight='bold')
                self.ax.set_ylim(bottom=0)
                self.ax.legend()

        elif view_mode == 'Peak Deconvolution':
            if data_state.peak_params is not None and len(data_state.peak_params) > 0:
                self.interactive_peaks = [list(p) for p in data_state.peak_params]
            elif data_state.peak_params is None:
                # 换数据/重反演后旧的交互峰不能复活（之前会沿用上一个数据集的峰）
                self.interactive_peaks = []
            self._render_peak_deconv_view()

        elif view_mode == 'Bode Plot (Mag)':
            self.ax.semilogx(f, np.abs(Z_exp), 'bo', markersize=5, label='|Z| Exp')
            if has_fit: self.ax.semilogx(f, np.abs(Z_fit), 'k-', linewidth=2.0, label='|Z| Fit')
            self.ax.set_xlabel("Frequency (Hz)", fontweight='bold')
            self.ax.set_ylabel("Magnitude ($\\Omega$)", fontweight='bold')
            self.ax.legend()

        elif view_mode == 'Bode Plot (Phase)':
            phase_exp = np.degrees(np.angle(Z_exp))
            self.ax.semilogx(f, phase_exp, 'bo', markersize=5, label='Phase Exp')
            if has_fit:
                phase_fit = np.degrees(np.angle(Z_fit))
                self.ax.semilogx(f, phase_fit, 'k-', linewidth=2.0, label='Phase Fit')
            self.ax.set_xlabel("Frequency (Hz)", fontweight='bold')
            self.ax.set_ylabel("Phase Angle ($^{\\circ}$)", fontweight='bold')
            self.ax.legend()

        elif view_mode == "Capacitance Spectroscopy (C'/C'')":
            self._render_capacitance_view(data_state)

        elif view_mode == 'Capacitance Distribution (DCT)':
            self._render_dct_view(data_state)

        elif view_mode == 'K-K Validation Residuals':
            kk = getattr(data_state, 'kk_result', None)
            if kk is not None:
                tolerance = kk.tolerance
                self.ax.axhspan(-tolerance, tolerance, color='#E8F5E9', alpha=0.7, zorder=0,
                                label=f'±{tolerance:g}% tolerance')
                self.ax.semilogx(kk.freq, kk.relative_re, 'bo-', markersize=4, linewidth=1.2,
                                 label='Re residual (%)')
                self.ax.semilogx(kk.freq, kk.relative_im, 'ro-', markersize=4, linewidth=1.2,
                                 label='Im residual (%)')
                self.ax.axhline(0, color='k', linestyle='--', linewidth=1.0, alpha=0.7)
                for line in (tolerance, -tolerance):
                    self.ax.axhline(line, color='gray', linestyle=':', linewidth=0.8)

                # 纵轴范围按实际残差自适应，超阈时不会被裁掉（原来硬编码 ±3%）
                span = float(np.max(np.abs(np.concatenate([kk.relative_re, kk.relative_im]))))
                limit = max(1.5 * tolerance, span * 1.15)
                self.ax.set_ylim(-limit, limit)

                verdict = "PASS" if kk.is_compliant else "FAIL"
                color = '#2E7D32' if kk.is_compliant else '#D95319'
                self.ax.text(0.02, 0.96,
                             f"Lin-KK {verdict}   RMS = {kk.rms_residual:.3f}%   "
                             f"max = {kk.max_residual:.3f}%   (tol {tolerance:g}%)",
                             transform=self.ax.transAxes, va='top', ha='left',
                             fontsize=10, fontweight='bold', color=color,
                             bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                                       edgecolor=color, alpha=0.9))

                self.ax.set_xlabel("Frequency (Hz)", fontweight='bold')
                self.ax.set_ylabel("Relative Lin-KK Residual (%)", fontweight='bold')
                self.ax.legend(loc='lower right', fontsize=8)

        if axis_cfg and axis_cfg.get('enabled') and not is_nyquist:
            self.ax.set_xlim(10**axis_cfg['x_min'], 10**axis_cfg['x_max'])
            self.ax.set_ylim(axis_cfg['y_min'], axis_cfg['y_max'])

        # 固定 8% 左边距装不下 "Capacitance (F)" 这类长纵轴标签（刻度也宽，如 0.0004），
        # 标签会被推到画布外裁掉（实测 x0 = -35.7 px）。改成按实际内容留边。
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.fig.tight_layout(pad=0.6)
        except (ValueError, RuntimeError) as exc:
            # 极端图例/注释会让 tight_layout 放弃；退回固定边距，但留下痕迹便于排查
            _LOGGER.debug("tight_layout 失败，退回固定边距：%s", exc)
            self.fig.subplots_adjust(left=0.14, right=0.96, top=0.94, bottom=0.10)

        self.canvas.draw()

    def _render_capacitance_view(self, data_state):
        """电容时间分布（DCT）：复电容 C'(τ)、C''(τ) 与各弛豫过程的等效电容。

        关系式见 core/capacitance.py：C* = 1/(jω(Z − R_s))（**必须减去串联电阻**），
        峰级 C = τ/R（R 取该峰分段积分面积）。峰级电容是"每个过程各自"的，不是整电极电容。
        """
        from core.capacitance import complex_capacitance

        freq = getattr(data_state, "freq", None)
        z_exp = getattr(data_state, "Z_exp", None)
        if freq is None or z_exp is None or data_state.gamma is None:
            self.ax.text(0.5, 0.5, "Load data and run the inversion first\nto see the capacitance distribution",
                         ha='center', va='center', transform=self.ax.transAxes, color='gray', fontsize=11)
            return

        series = float(getattr(data_state, "R_inf", 0.0) or 0.0)
        spectrum = complex_capacitance(freq, z_exp, series_resistance=series)
        self.ax.semilogx(spectrum.tau, spectrum.c_real, '-', color='#0072BD', linewidth=2.0,
                         label="C' (F)")
        self.ax.semilogx(spectrum.tau, spectrum.c_imag, '--', color='#D95319', linewidth=1.6,
                         label="C'' (F)")

        self.ax.set_xlabel("$\\tau = 1/(2\\pi f)$ (s)", fontweight='bold')
        self.ax.set_ylabel("Capacitance (F)", fontweight='bold')
        self.ax.axhline(0.0, color='gray', linewidth=0.8, alpha=0.5)
        self.ax.legend(loc='best')

    def _render_dct_view(self, data_state):
        """电容时间分布（DCT）：导纳域反演得到的 c(ln τ) = τ·γ_DCT 与累积电容。

        模型 Y = Y_∞ + jωC_∞ + ∫γ_DCT(lnτ)·jωτ/(1+jωτ)dlnτ（见 core/dct.py）。
        注意与"电容谱（C'/C''）"的区别：那条曲线是直接从 Z 换算的电容谱，
        **不是**反演出来的分布。
        """
        from core.dct import assess_dct_stability, dct_inversion

        freq = getattr(data_state, "freq", None)
        z_exp = getattr(data_state, "Z_exp", None)
        if freq is None or z_exp is None:
            self.ax.text(0.5, 0.5, "Load data first to see the\ncapacitance distribution (DCT)",
                         ha='center', va='center', transform=self.ax.transAxes, color='gray', fontsize=11)
            return
        try:
            result = dct_inversion(np.asarray(freq), np.asarray(z_exp), density=20)
        except Exception as exc:
            self.ax.text(0.5, 0.5, f"DCT inversion failed:\n{type(exc).__name__}: {exc}",
                         ha='center', va='center', transform=self.ax.transAxes, color='#D95319', fontsize=10)
            return

        self.ax.semilogx(result.tau, result.capacitance_density, '-', color='#0072BD',
                         linewidth=2.0, label="c(ln τ) = τ·γ_DCT (F)")
        self.ax.semilogx(result.tau, result.cumulative_capacitance(), '--', color='#D95319',
                         linewidth=1.5, label="cumulative C (F)")
        peaks = result.peak_capacitances()
        if peaks:
            self.ax.semilogx([p["tau"] for p in peaks], [p["capacitance"] for p in peaks],
                             linestyle='none', marker='o', markersize=8, markerfacecolor='none',
                             markeredgewidth=1.8, color='#2E7D32',
                             label=f"process C (n={len(peaks)})")
            for order, peak in enumerate(peaks, start=1):
                self.ax.annotate(f"C{order}={peak['capacitance']:.3g} F",
                                 xy=(peak["tau"], peak["capacitance"]), textcoords="offset points",
                                 xytext=(6, 6), fontsize=9, color='#2E7D32')
        self.ax.set_xlabel("$\\tau = 1/(2\\pi f)$ (s)", fontweight='bold')
        self.ax.set_ylabel("Capacitance (F)", fontweight='bold')
        self.ax.axhline(0.0, color='gray', linewidth=0.8, alpha=0.5)
        # 实测频带对应的 τ 范围：带外是外推，形状不可信
        tau_hi = 1.0 / (2.0 * np.pi * float(np.min(freq)))
        tau_lo = 1.0 / (2.0 * np.pi * float(np.max(freq)))
        self.ax.axvspan(tau_lo, tau_hi, color='#0072BD', alpha=0.06, label="measured τ band")

        # 稳定性：正则强度放大/缩小 3 倍后，积分值与峰数是否还挺得住
        stability = None
        try:
            stability = assess_dct_stability(np.asarray(freq), np.asarray(z_exp), density=20)
        except Exception:
            stability = None
        # 两行标题：一行放不下会被画布边缘裁掉（实测过）
        line1 = (f"DCT: C_total={result.C_total:.4g} F, C_inf={result.C_inf:.3g} F, "
                 f"Y_inf={result.Y_inf:.3g} S, R2={result.r2:.4f}")
        line2 = stability.summary_text() if stability is not None else ""
        self.ax.set_title(line1 + ("\n" + line2 if line2 else ""), fontsize=9.5)
        self.ax.legend(loc='best')

    def _render_peak_deconv_view(self):
        self.ax.clear()
        self._apply_scientific_grid(is_nyquist=False)

        if self.current_data_state is None or self.current_data_state.tau_vec is None:
            return

        tau = self.current_data_state.tau_vec
        gamma = self.current_data_state.gamma
        ln_tau = np.log(tau)

        if gamma is not None:
            self.ax.semilogx(tau, gamma, 'ko', markersize=3.5, label='Original DRT', alpha=0.85)

        num_peaks = len(self.interactive_peaks)
        if num_peaks > 0:
            gamma_sum = np.zeros_like(tau)
            for i, p in enumerate(self.interactive_peaks):
                amp, mu, sigma = p[0], p[1], p[2]
                eta = p[3] if len(p) > 3 else 0.25
                peak_curve = pseudo_voigt_func(ln_tau, amp, mu, sigma, eta)
                gamma_sum += peak_curve
                self.ax.fill_between(tau, peak_curve, 0, alpha=0.35, label=f'Peak {i+1}')
                
                tau_peak = np.exp(mu)
                marker_color = '#EBCB8B' if i == self.hover_peak_idx else '#D95319'
                self.ax.plot(tau_peak, amp, marker='d', markersize=8, color=marker_color, 
                             markeredgecolor='black', markeredgewidth=1.2, zorder=10)

            self.ax.semilogx(tau, gamma_sum, 'r--', linewidth=2.0, label='Sum of Peaks')

        self.ax.set_xlabel("$\\tau$ (s)", fontweight='bold')
        self.ax.set_ylabel("$\\gamma(\\ln \\tau)$ ($\\Omega$)", fontweight='bold')
        self.ax.set_ylim(bottom=0)
        self.ax.legend(loc='upper right')

        if self.current_axis_cfg and self.current_axis_cfg.get('enabled'):
            self.ax.set_xlim(10**self.current_axis_cfg['x_min'], 10**self.current_axis_cfg['x_max'])
            self.ax.set_ylim(self.current_axis_cfg['y_min'], self.current_axis_cfg['y_max'])
        
        self.canvas.draw()
