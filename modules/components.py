# modules/components.py
import numpy as np
from PyQt6.QtWidgets import (QWidget, QGridLayout, QPushButton, QComboBox, 
                             QCheckBox, QLabel, QTextEdit, QHBoxLayout, 
                             QVBoxLayout, QGroupBox, QSpinBox, QDoubleSpinBox, 
                             QLineEdit, QAbstractSpinBox)
from PyQt6.QtCore import pyqtSignal, Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from core.models import DRTParameters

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
    export_config_requested = pyqtSignal()
    export_report_requested = pyqtSignal()
    run_inversion_requested = pyqtSignal(DRTParameters)
    run_kk_requested = pyqtSignal()
    run_peak_requested = pyqtSignal()
    axis_update_requested = pyqtSignal()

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

        # 1. 数据输入区域
        self.btn_load = QPushButton("📂 1. Load EIS Data")
        self.btn_load.setMinimumHeight(35)
        self.btn_load.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(self.btn_load)

        # 2. 物理与算法网格参数配置
        grp_params = QGroupBox("Core Configuration")
        grid = QGridLayout(grp_params)
        grid.setContentsMargins(6, 8, 6, 8)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        row = 0
        hb_lc = QHBoxLayout()
        hb_lc.setContentsMargins(0, 0, 0, 0)
        hb_lc.setSpacing(10)
        self.cb_L0 = QCheckBox("Fit Inductance (L0)"); self.cb_L0.setChecked(True)
        self.cb_C0 = QCheckBox("Fit Capacitance (C0)")
        hb_lc.addWidget(self.cb_L0); hb_lc.addWidget(self.cb_C0)
        grid.addLayout(hb_lc, row, 0, 1, 2); row += 1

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
        self.cb_basis_auto = QCheckBox("Auto Basis"); self.cb_basis_auto.setChecked(True)
        self.dd_basis = QComboBox(); self.dd_basis.addItems(['Gaussian', 'C4 Matern', 'C2 Matern', 'B-Splines', 'Piecewise Linear'])
        hb_bs.addWidget(self.cb_basis_auto); hb_bs.addWidget(QLabel("Basis:")); hb_bs.addWidget(self.dd_basis)
        grid.addWidget(self.wg_basis_select, row, 0, 1, 2); row += 1

        self.wg_rbf_shape = QWidget()
        hb_rbf = QHBoxLayout(self.wg_rbf_shape); hb_rbf.setContentsMargins(0, 0, 0, 0); hb_rbf.setSpacing(4)
        hb_rbf.addWidget(QLabel("RBF Shape:"))
        self.dd_rbf_shape = QComboBox(); self.dd_rbf_shape.addItems(['FWHM Coefficient', 'Shape Factor'])
        self.spin_rbf_val = QDoubleSpinBox(); self.spin_rbf_val.setValue(2.0); self.spin_rbf_val.setMaximumWidth(50)
        hb_rbf.addWidget(self.dd_rbf_shape); hb_rbf.addWidget(self.spin_rbf_val)
        grid.addWidget(self.wg_rbf_shape, row, 0, 1, 2); row += 1

        self.cb_gcv = QCheckBox("Enable GCV for Optimal λ"); self.cb_gcv.setChecked(True)
        grid.addWidget(self.cb_gcv, row, 0, 1, 2); row += 1

        grid.addWidget(QLabel("Manual λ:"), row, 0)
        self.spin_lam = QDoubleSpinBox(); self.spin_lam.setDecimals(6); self.spin_lam.setRange(1e-7, 10.0); self.spin_lam.setValue(0.001); self.spin_lam.setEnabled(False)
        grid.addWidget(self.spin_lam, row, 1); row += 1

        hb_grid = QHBoxLayout(); hb_grid.setSpacing(4)
        hb_grid.addWidget(QLabel("Grid Density:"))
        self.spin_density = QSpinBox(); self.spin_density.setRange(5, 50); self.spin_density.setValue(20); self.spin_density.setMaximumWidth(50)
        hb_grid.addWidget(self.spin_density)
        hb_grid.addWidget(QLabel("Tau Ext:"))
        self.spin_tau_ext = QDoubleSpinBox(); self.spin_tau_ext.setRange(10, 10000); self.spin_tau_ext.setValue(1000); self.spin_tau_ext.setMaximumWidth(60)
        hb_grid.addWidget(self.spin_tau_ext)
        grid.addLayout(hb_grid, row, 0, 1, 2); row += 1
        
        lbl_axis = QLabel("------ Plot Display Range ------")
        lbl_axis.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_axis.setStyleSheet("color: gray;")
        grid.addWidget(lbl_axis, row, 0, 1, 2); row += 1

        self.cb_manual_axis = QCheckBox("Enable Manual Axes")
        grid.addWidget(self.cb_manual_axis, row, 0, 1, 2); row += 1

        self.wg_axes = QWidget()
        grid_ax = QGridLayout(self.wg_axes)
        grid_ax.setContentsMargins(0, 0, 0, 0)
        grid_ax.setSpacing(4)
        
        grid_ax.addWidget(QLabel("X(Log):"), 0, 0)
        self.spin_x_min = QDoubleSpinBox(); self.spin_x_min.setRange(-15, 15); self.spin_x_min.setValue(-5); self.spin_x_min.setMaximumWidth(55)
        self.spin_x_max = QDoubleSpinBox(); self.spin_x_max.setRange(-15, 15); self.spin_x_max.setValue(2); self.spin_x_max.setMaximumWidth(55)
        grid_ax.addWidget(self.spin_x_min, 0, 1)
        grid_ax.addWidget(QLabel("~"), 0, 2)
        grid_ax.addWidget(self.spin_x_max, 0, 3)

        grid_ax.addWidget(QLabel("Y Range:"), 1, 0)
        self.spin_y_min = QDoubleSpinBox(); self.spin_y_min.setRange(-1000, 1000); self.spin_y_min.setValue(0); self.spin_y_min.setMaximumWidth(55)
        self.spin_y_max = QDoubleSpinBox(); self.spin_y_max.setRange(-1000, 1000); self.spin_y_max.setValue(50); self.spin_y_max.setMaximumWidth(55)
        grid_ax.addWidget(self.spin_y_min, 1, 1)
        grid_ax.addWidget(QLabel("~"), 1, 2)
        grid_ax.addWidget(self.spin_y_max, 1, 3)
        
        grid.addWidget(self.wg_axes, row, 0, 1, 2); row += 1
        self.wg_axes.setEnabled(False) 

        grid.addWidget(QLabel("<b>Confidence Interval:</b>"), row, 0)
        self.dd_ci = QComboBox() 
        grid.addWidget(self.dd_ci, row, 1); row += 1

        layout.addWidget(grp_params)

        # 3. 核心计算执行区域
        self.btn_run_inv = QPushButton("⚡ 2. Run Global Inversion")
        self.btn_run_inv.setStyleSheet("background-color: #0072BD; color: white; font-weight: bold;")
        self.btn_run_inv.setMinimumHeight(38); self.btn_run_inv.setEnabled(False)
        layout.addWidget(self.btn_run_inv)

        self.btn_run_kk = QPushButton("🛡️ 2.1 Run K-K Consistency Check")
        self.btn_run_kk.setStyleSheet("background-color: #7A7A7A; color: white; font-weight: bold;")
        self.btn_run_kk.setMinimumHeight(30); self.btn_run_kk.setEnabled(False)
        layout.addWidget(self.btn_run_kk)

        # 4. 峰值多特征解卷积
        grp_peak = QGroupBox("------ Peak Deconvolution ------")
        grp_peak.setAlignment(Qt.AlignmentFlag.AlignCenter)
        peak_layout = QGridLayout(grp_peak)
        peak_layout.setContentsMargins(6, 8, 6, 8)
        peak_layout.setSpacing(4)
        
        peak_layout.addWidget(QLabel("Fit Mode:"), 0, 0)
        self.dd_peak_mode = QComboBox(); self.dd_peak_mode.addItems(['Auto Find', 'Manual Init'])
        peak_layout.addWidget(self.dd_peak_mode, 0, 1)
        
        self.lbl_peak_num = QLabel("Num Peaks:")
        peak_layout.addWidget(self.lbl_peak_num, 0, 2)
        
        self.spin_peaks = QSpinBox(); self.spin_peaks.setRange(1, 10); self.spin_peaks.setValue(3); self.spin_peaks.setMaximumWidth(45)
        peak_layout.addWidget(self.spin_peaks, 0, 3)
        
        self.lbl_manual_tau = QLabel("Init Taus:"); self.lbl_manual_tau.setVisible(False)
        peak_layout.addWidget(self.lbl_manual_tau, 1, 0)
        
        self.edit_manual_tau = QLineEdit("0.001, 0.1, 2"); self.edit_manual_tau.setVisible(False)
        peak_layout.addWidget(self.edit_manual_tau, 1, 1, 1, 3)

        self.btn_run_peak = QPushButton("🏔️ 3. Run Peak Deconvolution")
        self.btn_run_peak.setStyleSheet("background-color: #D95319; color: white; font-weight: bold;")
        self.btn_run_peak.setMinimumHeight(32); self.btn_run_peak.setEnabled(False)
        peak_layout.addWidget(self.btn_run_peak, 2, 0, 1, 4)
        
        layout.addWidget(grp_peak)

        # 5. 配置文件与 Excel 报告导出
        hb_exp = QHBoxLayout(); hb_exp.setSpacing(6)
        self.btn_exp_config = QPushButton("💾 Export Config")
        self.btn_exp_report = QPushButton("📊 4. Export Report")
        self.btn_exp_report.setStyleSheet("background-color: #77AB30; color: white; font-weight: bold;")
        self.btn_exp_report.setEnabled(False)
        hb_exp.addWidget(self.btn_exp_config); hb_exp.addWidget(self.btn_exp_report)
        layout.addLayout(hb_exp)

        self.txt_log = QTextEdit(); self.txt_log.setReadOnly(True)
        self.txt_log.setText("> Platform initialized. Clean Bayesian Routing Active.")
        layout.addWidget(self.txt_log)
        
    def _connect_signals(self):
        self.cb_gcv.toggled.connect(lambda checked: self.spin_lam.setEnabled(not checked))
        self.dd_mode.currentTextChanged.connect(self._toggle_dynamic_ui)
        self.dd_fw.currentTextChanged.connect(self._toggle_dynamic_ui)
        self.dd_bayes_method.currentTextChanged.connect(self._toggle_dynamic_ui)
        self.dd_peak_mode.currentTextChanged.connect(self._toggle_peak_mode)
        
        self.cb_manual_axis.toggled.connect(self.wg_axes.setEnabled)
        self.cb_manual_axis.toggled.connect(self.axis_update_requested.emit)
        self.spin_x_min.valueChanged.connect(self.axis_update_requested.emit)
        self.spin_x_max.valueChanged.connect(self.axis_update_requested.emit)
        self.spin_y_min.valueChanged.connect(self.axis_update_requested.emit)
        self.spin_y_max.valueChanged.connect(self.axis_update_requested.emit)
        self.dd_ci.currentTextChanged.connect(self.axis_update_requested.emit)
        
        self.btn_load.clicked.connect(self.load_requested.emit)
        self.btn_run_inv.clicked.connect(self._emit_params)
        self.btn_run_kk.clicked.connect(self.run_kk_requested.emit)
        self.btn_run_peak.clicked.connect(self.run_peak_requested.emit)
        self.btn_exp_config.clicked.connect(self.export_config_requested.emit)
        self.btn_exp_report.clicked.connect(self.export_report_requested.emit)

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
        if is_standard:
            self.dd_ci.addItems(['None', 'KKT Active Set', 'Bootstrap Residuals'])
            if current_ci in ['None', 'KKT Active Set', 'Bootstrap Residuals']:
                self.dd_ci.setCurrentText(current_ci)
        elif is_bayesian:
            self.dd_ci.addItems(['None', 'Bayesian Posterior'])
            if current_ci in ['None', 'Bayesian Posterior']:
                self.dd_ci.setCurrentText(current_ci)
        self.dd_ci.blockSignals(False)

    def _toggle_peak_mode(self, mode: str):
        is_manual = (mode == 'Manual Init')
        self.lbl_peak_num.setVisible(not is_manual); self.spin_peaks.setVisible(not is_manual)
        self.lbl_manual_tau.setVisible(is_manual); self.edit_manual_tau.setVisible(is_manual)

    def get_axis_config(self) -> dict:
        return {
            'enabled': self.cb_manual_axis.isChecked(),
            'x_min': self.spin_x_min.value(),
            'x_max': self.spin_x_max.value(),
            'y_min': self.spin_y_min.value(),
            'y_max': self.spin_y_max.value()
        }

    def get_all_params_dict(self) -> dict:
        """导出所有可调节的细粒度参数字典"""
        return {
            'Use_L0': self.cb_L0.isChecked(),
            'Use_C0': self.cb_C0.isChecked(),
            'Global_Mode': self.dd_mode.currentText(),
            'Framework': self.dd_fw.currentText(),
            'Data_Used': self.dd_data.currentText(),
            'Bayes_Method': self.dd_bayes_method.currentText(),
            'ARD_Max_Iter': self.spin_ard_iter.value(),
            'ARD_Tol': self.spin_ard_tol.value(),
            'Reg_Kernel': self.dd_kernel.currentText(),
            'Sparsity_Alpha': self.spin_alpha.value(),
            'Deriv_Order': self.dd_deriv.currentText(),
            'Use_Edge': self.cb_edge.isChecked(),
            'Basis_Auto': self.cb_basis_auto.isChecked(),
            'Basis_Type': self.dd_basis.currentText(),
            'RBF_Shape': self.dd_rbf_shape.currentText(),
            'RBF_Val': self.spin_rbf_val.value(),
            'Use_GCV': self.cb_gcv.isChecked(),
            'Manual_Lambda': self.spin_lam.value(),
            'Grid_Density': self.spin_density.value(),
            'Tau_Ext': self.spin_tau_ext.value(),
            'CI_Method': self.dd_ci.currentText(),
            'Peak_Fit_Mode': self.dd_peak_mode.currentText(),
            'Num_Peaks': self.spin_peaks.value()
        }

    def _emit_params(self):
        params = DRTParameters(
            use_L0=self.cb_L0.isChecked(), use_C0=self.cb_C0.isChecked(),
            mode=self.dd_mode.currentText(), framework=self.dd_fw.currentText(),
            data_used=self.dd_data.currentText(), bayes_method=self.dd_bayes_method.currentText(),
            ard_max_iter=self.spin_ard_iter.value(), ard_tol=self.spin_ard_tol.value(),
            reg_kernel=self.dd_kernel.currentText(),
            sparsity_alpha=self.spin_alpha.value(), deriv_order=self.dd_deriv.currentText(),
            use_edge=self.cb_edge.isChecked(),
            basis_auto=self.cb_basis_auto.isChecked(), basis_type=self.dd_basis.currentText(),
            rbf_shape=self.dd_rbf_shape.currentText(), rbf_val=self.spin_rbf_val.value(),
            use_gcv=self.cb_gcv.isChecked(), lam_manual=self.spin_lam.value(),
            density=self.spin_density.value(), tau_ext=self.spin_tau_ext.value(),
            ci_method=self.dd_ci.currentText(), peak_mode=self.dd_peak_mode.currentText(),
            num_peaks=self.spin_peaks.value()
        )
        self.run_inversion_requested.emit(params)

    def log(self, msg: str):
        self.txt_log.append(f"> {msg}")
        scrollbar = self.txt_log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def enable_processing(self, state: bool):
        self.btn_run_inv.setEnabled(state)

    def enable_post_processing(self, state: bool):
        self.btn_run_kk.setEnabled(state); self.btn_run_peak.setEnabled(state)
        self.btn_exp_report.setEnabled(state)


class PlotPanel(QWidget):
    """右侧独立的高性能图形多视图画布组件类"""
    def __init__(self):
        super().__init__()
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        self.dd_view = QComboBox()
        self.dd_view.addItems([
            'Nyquist Plot (EIS Data)', 'Relaxation Time (DRT)', 'Peak Deconvolution', 
            'Bode Plot (Mag)', 'Bode Plot (Phase)', 'K-K Validation Residuals'
        ])
        self.dd_view.setStyleSheet("font-size: 14px; font-weight: bold; padding: 5px;")
        layout.addWidget(self.dd_view)

        self.fig = Figure()
        self.fig.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.15)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)
        self._apply_scientific_grid()

    def _apply_scientific_grid(self):
        self.ax.set_box_aspect(1)
        self.ax.grid(True, which='major', color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        self.ax.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.2)
        for spine in self.ax.spines.values():
            spine.set_linewidth(1.0)
        self.canvas.draw()

    def update_plot(self, data_state, view_mode: str, axis_cfg: dict = None):
        self.ax.clear()
        self._apply_scientific_grid()
        
        if not data_state.is_loaded():
            return

        f = data_state.freq; Z_exp = data_state.Z_exp; Z_fit = data_state.Z_fit
        has_fit = Z_fit is not None

        if view_mode == 'Nyquist Plot (EIS Data)':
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
                
            self.ax.set_xlabel("Z' ($\\Omega$)"); self.ax.set_ylabel("-Z'' ($\\Omega$)")
            self.ax.legend()
            
        elif view_mode == 'Relaxation Time (DRT)':
            gamma = data_state.gamma
            if gamma is not None:
                if data_state.gamma_lower is not None and not np.array_equal(data_state.gamma_lower, data_state.gamma):
                    self.ax.fill_between(data_state.tau_vec, data_state.gamma_lower, data_state.gamma_upper, 
                                         color='#D9D9FA', alpha=0.6, label='Confidence Interval')
                self.ax.semilogx(data_state.tau_vec, gamma, 'k-', linewidth=2.0, label='DRT Profile')
                self.ax.set_xlabel("$\\tau$ (s)"); self.ax.set_ylabel("$\\gamma(\\ln \\tau)$ ($\\Omega$)")
                self.ax.set_ylim(bottom=0)
                self.ax.legend()

        elif view_mode == 'Peak Deconvolution':
            gamma = data_state.gamma; gamma_peaks = data_state.gamma_peaks
            if gamma is not None and gamma_peaks is not None:
                self.ax.semilogx(data_state.tau_vec, gamma, 'ko', markersize=4, label='Original DRT')
                num_peaks = gamma_peaks.shape[1]
                for i in range(num_peaks):
                    self.ax.fill_between(data_state.tau_vec, gamma_peaks[:, i], 0, alpha=0.4, label=f'Peak {i+1}')
                gamma_peak_sum = data_state.gamma_peak_sum
                if gamma_peak_sum is not None:
                    self.ax.semilogx(data_state.tau_vec, gamma_peak_sum, 'r--', linewidth=2.0, label='Sum of Peaks')
                self.ax.set_xlabel("$\\tau$ (s)"); self.ax.set_ylabel("$\\gamma(\\ln \\tau)$ ($\\Omega$)")
                self.ax.set_ylim(bottom=0)
                self.ax.legend()

        elif view_mode == 'Bode Plot (Mag)':
            self.ax.semilogx(f, np.abs(Z_exp), 'bo', markersize=5, label='|Z| Exp')
            if has_fit: self.ax.semilogx(f, np.abs(Z_fit), 'k-', linewidth=2.0, label='|Z| Fit')
            self.ax.set_xlabel("Frequency (Hz)"); self.ax.set_ylabel("Magnitude ($\\Omega$)")
            self.ax.legend()

        elif view_mode == 'Bode Plot (Phase)':
            phase_exp = np.degrees(np.angle(Z_exp))
            self.ax.semilogx(f, phase_exp, 'bo', markersize=5, label='Phase Exp')
            if has_fit:
                phase_fit = np.degrees(np.angle(Z_fit))
                self.ax.semilogx(f, phase_fit, 'k-', linewidth=2.0, label='Phase Fit')
            self.ax.set_xlabel("Frequency (Hz)"); self.ax.set_ylabel("Phase Angle ($^{\\circ}$)")
            self.ax.legend()

        elif view_mode == 'K-K Validation Residuals':
            KK_re = data_state.KK_res_re
            if KK_re is not None:
                self.ax.semilogx(f, KK_re / np.abs(Z_exp) * 100, 'bo-', markersize=4, linewidth=1.2, label='Re (%)')
                self.ax.semilogx(f, data_state.KK_res_im / np.abs(Z_exp) * 100, 'ro-', markersize=4, linewidth=1.2, label='Im (%)')
                self.ax.axhline(0, color='k', linestyle='-', linewidth=1.0)
                self.ax.set_xlabel("Frequency (Hz)"); self.ax.set_ylabel("Relative Error (%)")
                self.ax.legend()

        if axis_cfg and axis_cfg.get('enabled') and view_mode != 'Nyquist Plot (EIS Data)':
            self.ax.set_xlim(10**axis_cfg['x_min'], 10**axis_cfg['x_max'])
            self.ax.set_ylim(axis_cfg['y_min'], axis_cfg['y_max'])

        self.canvas.draw()