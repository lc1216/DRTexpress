# modules/drt_batch.py
import os
import sys
import re
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QGridLayout)
from PyQt6.QtCore import pyqtSignal, Qt, QThread
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

def parse_sort_key(filename: str):
    """
    自然时序排序键解析：
    支持 EIS-p-1.csv, EIS-p-1_DRT.csv, EIS_n_30.txt 等
    返回元组: (类别权重, 充放电方向[0=p/充, 1=n/放, 2=其他], 序号, 原始名称)
    """
    fname = os.path.basename(filename).strip()
    match = re.search(r'eis[\-_]?([pn])?[\-_]?(\d+)', fname, re.IGNORECASE)
    if match:
        direction = match.group(1)
        num = int(match.group(2))
        dir_order = 0 if (direction and direction.lower() == 'p') else (1 if (direction and direction.lower() == 'n') else 2)
        return (0, dir_order, num, fname)
    
    num_match = re.search(r'(\d+)', fname)
    if num_match:
        return (1, 2, int(num_match.group(1)), fname)
        
    return (2, 2, 999999, fname)

def get_valid_input_eis_files(dir_path: str) -> list:
    """提取预处理目录中的有效 EIS 输入谱图文件"""
    if not os.path.exists(dir_path):
        return []
    valid = []
    for f in os.listdir(dir_path):
        f_lower = f.lower()
        if not f_lower.endswith(('.csv', '.txt')):
            continue
        if f_lower.endswith(('_parameters.txt', '_drt.csv', '_summary_report.xlsx')):
            continue
        if f_lower.startswith('gcd'):
            continue
        if f_lower.startswith('eis'):
            valid.append(os.path.join(dir_path, f))
    valid.sort(key=parse_sort_key)
    return valid

def get_valid_output_drt_files(dir_path: str) -> list:
    """提取 DRT 结果目录中的输出数据文件"""
    if not os.path.exists(dir_path):
        return []
    valid = []
    for f in os.listdir(dir_path):
        f_lower = f.lower()
        if not f_lower.endswith('.csv'):
            continue
        if f_lower.startswith(('batch_drt_summary', 'insitu')):
            continue
        if f_lower.startswith('eis') or f_lower.endswith('_drt.csv'):
            valid.append(os.path.join(dir_path, f))
    valid.sort(key=parse_sort_key)
    return valid


class BatchDRTWorker(QThread):
    """
    异步批处理工作流：集成物理扩散核提取与多峰误差上下界持久化。
    """
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(int, str)
    error = pyqtSignal(str)

    def __init__(self, files, out_dir, prefix, params):
        super().__init__()
        self.files = files
        self.out_dir = out_dir
        self.prefix = prefix
        self.params = params  

    def run(self):
        try:
            if not os.path.exists(self.out_dir):
                os.makedirs(self.out_dir)
                
            success_count = 0
            total = len(self.files)
            summary_records = []
            
            import core.math_engine as eng

            for i, filepath in enumerate(self.files):
                filename = os.path.basename(filepath)
                self.progress.emit(i + 1, total, filename)
                
                try:
                    data_list = []
                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        for line in f:
                            line_str = line.strip()
                            if not line_str or line_str.startswith(('#', '%')):
                                continue
                            parts = line_str.replace(',', ' ').split()
                            try:
                                nums = [float(p) for p in parts]
                                if len(nums) >= 3:
                                    data_list.append(nums[:3])
                            except ValueError:
                                continue
                                
                    data = np.array(data_list)
                    if data.ndim != 2 or data.shape[0] < 5 or data.shape[1] < 3:
                        continue

                    res = eng.run_internal_batch_drt(data, self.params)

                    if res is not None:
                        name_no_ext = os.path.splitext(filename)[0]
                        save_name = f"{self.prefix}-{name_no_ext}.csv" if self.prefix else f"{name_no_ext}_DRT.csv"
                        save_path = os.path.join(self.out_dir, save_name)
                        
                        df_drt = pd.DataFrame({
                            'Freq_Hz': res['freq_out'],
                            'Tau_s': res['tau_vec'],
                            'Log_Tau': np.log10(res['tau_vec']),
                            'Gamma_Ohm': res['gamma']
                        })
                        df_drt.to_csv(save_path, index=False, float_format='%.8e')
                        
                        sort_key = parse_sort_key(filename)
                        stage_label = "Charge (p)" if sort_key[1] == 0 else ("Discharge (n)" if sort_key[1] == 1 else "Unknown")
                        seq_idx = sort_key[2] if sort_key[0] == 0 else (i + 1)

                        row_info = {
                            'Sequence': i + 1,
                            'Stage': stage_label,
                            'Stage_Index': seq_idx,
                            'Filename': filename,
                            'R_inf_Ohm': res['R_inf'],
                            'L0_uH': res['L_0'] * 1e6 if res['L_0'] else 0.0,
                            'C0_F': res['C_0'] if res['C_0'] else 0.0,
                            'R_diff_phys_Ohm': res.get('R_diff_phys', 0.0),
                            'Lambda': res['lam_opt']
                        }
                        
                        if 'peak_results' in res and res['peak_results']:
                            row_info.update(res['peak_results'])

                        summary_records.append(row_info)
                        success_count += 1
                        
                except Exception as file_error:
                    self.error.emit(f"文件 {filename} 处理失败: {str(file_error)}")
                    continue

            summary_path = os.path.join(self.out_dir, "Batch_DRT_Summary_Report.xlsx")
            if summary_records:
                pd.DataFrame(summary_records).to_excel(summary_path, index=False)
                
            self.finished.emit(success_count, summary_path)
            
        except Exception as e:
            self.error.emit(f"流水线终止错误: {str(e)}")


class ModDrtBatch(QWidget):
    """大批量电化学阻抗谱(EIS)管线式自动化处理与单视窗多谱图叠加可视化模块"""
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.raw_files = []
        self.drt_params = {}      
        self.plot_panel = QWidget() 
        self._init_ui()
        
    def _init_ui(self):
        left_layout = QVBoxLayout(self)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        
        # 1. 原始数据输入
        grp_input = QGroupBox("1. Raw EIS Data Input")
        lay_input = QVBoxLayout(grp_input)
        self.lbl_files = QLabel("No files selected.")
        self.lbl_files.setStyleSheet("color: gray;")
        self.btn_load = QPushButton("📂 Select Raw Data Files...")
        self.btn_load.clicked.connect(self._handle_load_files)
        lay_input.addWidget(self.lbl_files)
        lay_input.addWidget(self.btn_load)
        left_layout.addWidget(grp_input)
        
        # 2. 预处理
        grp_pre = QGroupBox("2. Preprocessing Extraction")
        lay_pre = QVBoxLayout(grp_pre)
        
        hb_pre_dir = QHBoxLayout()
        self.edit_pre_dir = QLineEdit(os.path.join(os.getcwd(), "EIS_Preprocessed"))
        btn_pre_dir = QPushButton("Browse...")
        btn_pre_dir.clicked.connect(lambda: self._browse_dir(self.edit_pre_dir))
        hb_pre_dir.addWidget(QLabel("Save Dir:"))
        hb_pre_dir.addWidget(self.edit_pre_dir)
        hb_pre_dir.addWidget(btn_pre_dir)
        lay_pre.addLayout(hb_pre_dir)
        
        hb_pre_opt = QHBoxLayout()
        self.edit_pre_prefix = QLineEdit()
        self.dd_pre_ext = QComboBox()
        self.dd_pre_ext.addItems([".csv", ".txt"])
        hb_pre_opt.addWidget(QLabel("Prefix:"))
        hb_pre_opt.addWidget(self.edit_pre_prefix)
        hb_pre_opt.addWidget(QLabel("Ext:"))
        hb_pre_opt.addWidget(self.dd_pre_ext)
        lay_pre.addLayout(hb_pre_opt)
        
        self.btn_pre = QPushButton("⚙️ Execute Preprocessing (Clean Data)")
        self.btn_pre.setStyleSheet("color: #005500; font-weight: bold;")
        self.btn_pre.clicked.connect(self._handle_preprocessing)
        lay_pre.addWidget(self.btn_pre)
        
        hb_pre_view = QHBoxLayout()
        self.dd_eis_x = QComboBox()
        self.dd_eis_y = QComboBox()
        eis_cols = ["Freq/Hz", "Z'/ohm", "Z''/ohm", "|Z|/ohm", "Phase/deg", "-Z''/ohm"]
        self.dd_eis_x.addItems(eis_cols); self.dd_eis_x.setCurrentText("Z'/ohm")
        self.dd_eis_y.addItems(eis_cols); self.dd_eis_y.setCurrentText("-Z''/ohm")
        btn_view_eis = QPushButton("👀 Preview EIS")
        btn_view_eis.clicked.connect(self._preview_eis)
        hb_pre_view.addWidget(QLabel("X:"))
        hb_pre_view.addWidget(self.dd_eis_x)
        hb_pre_view.addWidget(QLabel("Y:"))
        hb_pre_view.addWidget(self.dd_eis_y)
        hb_pre_view.addWidget(btn_view_eis)
        lay_pre.addLayout(hb_pre_view)
        left_layout.addWidget(grp_pre)
        
        # 3. 批量 DRT
        grp_drt = QGroupBox("3. Batch DRT Inversion & Confidence Fit")
        lay_drt = QVBoxLayout(grp_drt)
        
        hb_drt_dir = QHBoxLayout()
        self.edit_drt_dir = QLineEdit(os.path.join(os.getcwd(), "DRT_Results"))
        btn_drt_dir = QPushButton("Browse...")
        btn_drt_dir.clicked.connect(lambda: self._browse_dir(self.edit_drt_dir))
        hb_drt_dir.addWidget(QLabel("Save Dir:"))
        hb_drt_dir.addWidget(self.edit_drt_dir)
        hb_drt_dir.addWidget(btn_drt_dir)
        lay_drt.addLayout(hb_drt_dir)
        
        hb_drt_opt = QHBoxLayout()
        self.edit_drt_prefix = QLineEdit()
        self.btn_load_params = QPushButton("📥 Load Parameters File (*.txt)")
        self.btn_load_params.setStyleSheet("font-weight: bold;")
        self.btn_load_params.clicked.connect(self._load_params)
        hb_drt_opt.addWidget(QLabel("Prefix:"))
        hb_drt_opt.addWidget(self.edit_drt_prefix)
        hb_drt_opt.addWidget(self.btn_load_params)
        lay_drt.addLayout(hb_drt_opt)
        
        self.lbl_param_status = QLabel("Parameter Status: Auto-syncing with Single DRT Panel")
        self.lbl_param_status.setStyleSheet("color: #0072BD; font-size: 11px; font-weight: bold;")
        lay_drt.addWidget(self.lbl_param_status)
        
        self.btn_run_drt = QPushButton("🚀 Execute Batch DRT Pipeline")
        self.btn_run_drt.setMinimumHeight(40)
        self.btn_run_drt.setStyleSheet("background-color: #0072BD; color: white; font-weight: bold;")
        self.btn_run_drt.clicked.connect(self._handle_batch_drt)
        lay_drt.addWidget(self.btn_run_drt)
        
        hb_drt_view = QHBoxLayout()
        self.dd_drt_x = QComboBox()
        self.dd_drt_y = QComboBox()
        drt_cols = ["Freq_Hz", "Tau_s", "Log_Tau", "Gamma_Ohm"]
        self.dd_drt_x.addItems(drt_cols); self.dd_drt_x.setCurrentText("Tau_s")
        self.dd_drt_y.addItems(drt_cols); self.dd_drt_y.setCurrentText("Gamma_Ohm")
        btn_view_drt = QPushButton("📈 Preview DRT")
        btn_view_drt.clicked.connect(self._preview_drt)
        hb_drt_view.addWidget(QLabel("X:"))
        hb_drt_view.addWidget(self.dd_drt_x)
        hb_drt_view.addWidget(QLabel("Y:"))
        hb_drt_view.addWidget(self.dd_drt_y)
        hb_drt_view.addWidget(btn_view_drt)
        lay_drt.addLayout(hb_drt_view)
        
        left_layout.addWidget(grp_drt)
        left_layout.addStretch()
        
        # 右侧图表
        right_layout = QVBoxLayout(self.plot_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(8)
        
        grid_ctrl = QGridLayout()
        grid_ctrl.setVerticalSpacing(6)
        grid_ctrl.setHorizontalSpacing(10)
        
        grid_ctrl.addWidget(QLabel("<b>Display View:</b>"), 0, 0)
        self.dd_panel_view = QComboBox()
        self.dd_panel_view.addItems(["EIS Data Overlay", "DRT Results Overlay"])
        self.dd_panel_view.currentTextChanged.connect(self._update_render_style_options)
        grid_ctrl.addWidget(self.dd_panel_view, 0, 1)
        
        grid_ctrl.addWidget(QLabel("<b>Render Style:</b>"), 0, 2)
        self.dd_render_style = QComboBox()
        self.dd_render_style.currentTextChanged.connect(self._render_current_view)
        grid_ctrl.addWidget(self.dd_render_style, 0, 3)
        
        grid_ctrl.addWidget(QLabel("<b>Colormap:</b>"), 0, 4)
        self.dd_cmap = QComboBox()
        self.dd_cmap.addItem("Coolwarm (冷暖红蓝渐变)", "coolwarm")
        self.dd_cmap.addItem("Jet (经典彩虹色)", "jet")
        self.dd_cmap.addItem("Rainbow (多彩霓虹色)", "rainbow")
        self.dd_cmap.addItem("Seismic (极化深演红蓝)", "seismic")
        self.dd_cmap.addItem("Viridis (高对比学术翠绿)", "viridis")
        self.dd_cmap.addItem("Plasma (炫光极光黄紫)", "plasma")
        self.dd_cmap.addItem("Inferno (暗夜炽热熔岩)", "inferno")
        self.dd_cmap.addItem("Spectral (对称光谱蓝绿红)", "Spectral")
        self.dd_cmap.addItem("RdYlBu (经典红黄深蓝)", "RdYlBu")
        self.dd_cmap.addItem("Ocean (渐进蔚蓝深海)", "ocean")
        self.dd_cmap.currentIndexChanged.connect(self._render_current_view)
        grid_ctrl.addWidget(self.dd_cmap, 0, 5)
        
        grid_ctrl.addWidget(QLabel("<b>Ratio (H:W):</b>"), 1, 0)
        hb_aspect = QHBoxLayout()
        self.spin_aspect_h = QDoubleSpinBox(); self.spin_aspect_h.setRange(0.1, 10.0); self.spin_aspect_h.setValue(3.0); self.spin_aspect_h.setSingleStep(0.5); self.spin_aspect_h.setDecimals(1)
        self.spin_aspect_w = QDoubleSpinBox(); self.spin_aspect_w.setRange(0.1, 10.0); self.spin_aspect_w.setValue(4.0); self.spin_aspect_w.setSingleStep(0.5); self.spin_aspect_w.setDecimals(1)
        self.spin_aspect_h.valueChanged.connect(self._render_current_view)
        self.spin_aspect_w.valueChanged.connect(self._render_current_view)
        hb_aspect.addWidget(self.spin_aspect_h); hb_aspect.addWidget(QLabel(":")); hb_aspect.addWidget(self.spin_aspect_w)
        grid_ctrl.addLayout(hb_aspect, 1, 1)
        
        right_layout.addLayout(grid_ctrl)
        
        self.fig = Figure()
        self.canvas = FigureCanvas(self.fig)
        right_layout.addWidget(self.canvas)
        
        self.ax = self.fig.add_subplot(111)
        self._update_render_style_options("EIS Data Overlay")

    def _update_render_style_options(self, view_text):
        self.dd_render_style.blockSignals(True)
        self.dd_render_style.clear()
        if view_text == "EIS Data Overlay":
            self.dd_render_style.addItems(["Plane Curve (平面曲线)", "3D Waterfall Point-Line (三维瀑布点线)"])
        else:
            self.dd_render_style.addItems(["Plane Curve (平面曲线)", "2D Map (二维图)", "Ridge Plot (山脉图)"])
        self.dd_render_style.blockSignals(False)
        self._render_current_view()

    def _apply_scientific_grid(self, ax, title, xlabel, ylabel, is_3d=False):
        ax.grid(True, which='major', color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        if not is_3d:
            ax.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.2)
            for spine in ax.spines.values():
                spine.set_linewidth(1.0)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(xlabel, fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        
        h_val = self.spin_aspect_h.value()
        w_val = self.spin_aspect_w.value()
        if w_val > 0:
            if is_3d:
                ax.set_box_aspect((w_val, w_val * 0.75, h_val))
            else:
                ax.set_box_aspect(h_val / w_val)

    def _browse_dir(self, line_edit):
        folder = QFileDialog.getExistingDirectory(self, "Select Directory", os.getcwd())
        if folder: line_edit.setText(folder)

    def _load_params(self):
        file, _ = QFileDialog.getOpenFileName(self, "Select Parameter Config", "", "Text Files (*.txt);;All Files (*)")
        if not file: 
            return
            
        try:
            params_dict = {}
            with open(file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line_str = line.strip()
                    if not line_str or line_str.startswith(('%', '#', '[')): 
                        continue
                    if '=' in line_str:
                        key, val_str = line_str.split('=', 1)
                        key = key.strip()
                        val_str = val_str.strip()
                        if val_str.lower() == 'true': 
                            val = True
                        elif val_str.lower() == 'false': 
                            val = False
                        elif key == 'Peak_Tau_Positions' and val_str:
                            val = [float(t.strip()) for t in val_str.split(',') if t.strip()]
                        else:
                            try:
                                val = float(val_str) if ('.' in val_str or 'e' in val_str.lower()) else int(val_str)
                            except ValueError:
                                val = val_str
                        params_dict[key] = val
                        
            self.drt_params = params_dict
            
            if params_dict.get('Peak_Deconv_Enabled') and 'Peak_Tau_Positions' in params_dict:
                num_p = len(params_dict['Peak_Tau_Positions'])
                self.lbl_param_status.setText(f"Active Template: {num_p} Peaks Locked with Confidence Engine")
                self.lbl_param_status.setStyleSheet("color: #2E7D32; font-size: 11px; font-weight: bold;")
            else:
                self.lbl_param_status.setText(f"Active File: [{os.path.basename(file)}] (No Peak Template)")
                self.lbl_param_status.setStyleSheet("color: #D95319; font-size: 11px; font-weight: bold;")

            self.log_ready.emit(f"✅ 成功加载外部拟合与峰位配置 [{os.path.basename(file)}] (生效参数项: {len(params_dict)})")
        except Exception as e:
            QMessageBox.critical(self, "Parse Error", f"Failed to parse config file: {e}")

    def get_active_parameters(self) -> dict:
        if self.drt_params:
            p = self.drt_params
            framework = p.get('Framework', 'Discrete Regularization')
            use_rbf = (framework == 'Basis Functions') or p.get('Use_RBF', False)
            
            return {
                'Global_Mode': p.get('Global_Mode', 'Standard DRT'),
                'Framework': framework,
                'Data_Used': p.get('Data_Used', 'Combined Re-Im Data'),
                'Use_L0': p.get('Use_L0', False),
                'Use_C0': p.get('Use_C0', False),
                'Use_Diff_Model': p.get('Use_Diff_Model', True),
                'Tau_Diff': p.get('Tau_Diff', 5.0),
                'Reg_Kernel': p.get('Reg_Kernel', 'Elastic Net'),
                'Sparsity_Alpha': p.get('Sparsity_Alpha', p.get('L1_Ratio', 0.15)),
                'Deriv_Order': p.get('Deriv_Order', '2nd-order'),
                'Use_Edge': p.get('Use_Edge', True),
                'Use_RBF': use_rbf,
                'Basis_Auto': p.get('Basis_Auto', True),
                'Basis_Type': p.get('Basis_Type', 'Gaussian'),
                'RBF_Shape': p.get('RBF_Shape', 'FWHM Coefficient'),
                'RBF_Val': p.get('RBF_Val', 2.0),
                'Use_GCV': p.get('Use_GCV', True),
                'Manual_Lambda': p.get('Manual_Lambda', 0.001),
                'Grid_Density': p.get('Grid_Density', 20),
                'Tau_Ext': p.get('Tau_Ext', 1000.0),
                'f_min': p.get('f_min', 0.0),
                'f_max': p.get('f_max', 1e9),
                'Peak_Deconv_Enabled': p.get('Peak_Deconv_Enabled', False),
                'Peak_Tau_Positions': p.get('Peak_Tau_Positions', [])
            }

        main_win = self.window()
        single_mod = None
        if hasattr(main_win, 'module_cache'):
            for inst in main_win.module_cache.values():
                if inst.__class__.__name__ == 'ModDrtSingle':
                    single_mod = inst
                    break

        if single_mod and hasattr(single_mod, 'ctrl_panel'):
            ui = single_mod.ctrl_panel
            fw = ui.dd_fw.currentText()
            
            peak_deconv_enabled = False
            init_taus = []
            if hasattr(single_mod, 'data_state') and single_mod.data_state.peak_params is not None:
                peak_deconv_enabled = True
                init_taus = [float(np.exp(p[1])) for p in single_mod.data_state.peak_params]

            return {
                'Global_Mode': ui.dd_mode.currentText(),
                'Framework': fw,
                'Data_Used': ui.dd_data.currentText(),
                'Use_L0': ui.cb_L0.isChecked(),
                'Use_C0': ui.cb_C0.isChecked(),
                'Use_Diff_Model': True,
                'Tau_Diff': 5.0,
                'Reg_Kernel': ui.dd_kernel.currentText(),
                'Sparsity_Alpha': ui.spin_alpha.value(),
                'Deriv_Order': ui.dd_deriv.currentText(),
                'Use_Edge': ui.cb_edge.isChecked(),
                'Use_RBF': (fw == 'Basis Functions'),
                'Basis_Auto': ui.cb_basis_auto.isChecked(),
                'Basis_Type': ui.dd_basis.currentText(),
                'RBF_Shape': ui.dd_rbf_shape.currentText(),
                'RBF_Val': ui.spin_rbf_val.value(),
                'Use_GCV': ui.cb_gcv.isChecked(),
                'Manual_Lambda': ui.spin_lam.value(),
                'Grid_Density': ui.spin_density.value(),
                'Tau_Ext': ui.spin_tau_ext.value(),
                'f_min': ui.spin_f_min.value(),
                'f_max': ui.spin_f_max.value(),
                'Peak_Deconv_Enabled': peak_deconv_enabled,
                'Peak_Tau_Positions': init_taus
            }

        return {
            'Global_Mode': 'Standard DRT',
            'Framework': 'Discrete Regularization',
            'Data_Used': 'Combined Re-Im Data',
            'Use_L0': False,
            'Use_C0': False,
            'Use_Diff_Model': True,
            'Tau_Diff': 5.0,
            'Reg_Kernel': 'Elastic Net',
            'Sparsity_Alpha': 0.15,
            'Deriv_Order': '2nd-order',
            'Use_Edge': True,
            'Use_RBF': False,
            'Basis_Auto': True,
            'Basis_Type': 'Gaussian',
            'RBF_Shape': 'FWHM Coefficient',
            'RBF_Val': 2.0,
            'Use_GCV': True,
            'Manual_Lambda': 0.001,
            'Grid_Density': 20,
            'Tau_Ext': 1000.0,
            'f_min': 0.0,
            'f_max': 1e9,
            'Peak_Deconv_Enabled': False,
            'Peak_Tau_Positions': []
        }

    def _handle_load_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Raw EIS Files", "", "Data Files (*.txt *.csv *.xls *.dat);;All Files (*)")
        if files:
            valid_files = [f for f in files if os.path.basename(f).lower().startswith('eis')]
            valid_files.sort(key=parse_sort_key)
            self.raw_files = valid_files
            self.lbl_files.setText(f"{len(valid_files)} EIS files matched and sorted.")
            self.lbl_files.setStyleSheet("color: #2E7D32; font-weight: bold;")
            self.log_ready.emit(f"✅ 成功载入并按充放电时序排序 {len(valid_files)} 组真实 EIS 阻抗谱。")

    def _handle_preprocessing(self):
        if not self.raw_files:
            QMessageBox.warning(self, "Warning", "Please load raw files first.")
            return
        
        out_dir = self.edit_pre_dir.text()
        if not os.path.exists(out_dir): 
            os.makedirs(out_dir)
        
        prefix = self.edit_pre_prefix.text().strip()
        ext = self.dd_pre_ext.currentText()
        delimiter = ',' if ext == '.csv' else '\t'
        
        success_count = 0
        for fp in self.raw_files:
            try:
                data_list = []
                with open(fp, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        line_str = line.strip()
                        if not line_str or line_str.startswith(('#', '%')):
                            continue
                        parts = line_str.replace(',', ' ').split()
                        try:
                            nums = [float(p) for p in parts]
                            if len(nums) >= 3:
                                data_list.append(nums[:3])
                        except ValueError:
                            continue

                data = np.array(data_list)
                if data.ndim == 2 and data.shape[0] > 0 and data.shape[1] >= 3:
                    base_name = os.path.splitext(os.path.basename(fp))[0]
                    new_name = f"{prefix}-{base_name}{ext}" if prefix else f"{base_name}{ext}"
                    np.savetxt(os.path.join(out_dir, new_name), data, delimiter=delimiter, fmt='%.8e')
                    success_count += 1
            except Exception as e:
                self.log_ready.emit(f"⚠️ 预处理跳过文件 {os.path.basename(fp)}: {str(e)}")
                continue
                
        self.log_ready.emit(f"✅ Preprocessing complete: {success_count}/{len(self.raw_files)} files saved.")

    def _preview_eis(self):
        self.dd_panel_view.blockSignals(True)
        self.dd_panel_view.setCurrentText("EIS Data Overlay")
        self.dd_panel_view.blockSignals(False)
        self._update_render_style_options("EIS Data Overlay")

    def _preview_drt(self):
        self.dd_panel_view.blockSignals(True)
        self.dd_panel_view.setCurrentText("DRT Results Overlay")
        self.dd_panel_view.blockSignals(False)
        self._update_render_style_options("DRT Results Overlay")

    def _render_current_view(self):
        self.fig.clear()
        current_mode = self.dd_panel_view.currentText()
        style = self.dd_render_style.currentText()
        cmap_key = self.dd_cmap.currentData()
        
        if not style: 
            return 

        if current_mode == "EIS Data Overlay":
            pre_dir = self.edit_pre_dir.text()
            files = get_valid_input_eis_files(pre_dir)
            if not files:
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "EIS Data Preview", "Z' ($\\Omega$)", "-Z'' ($\\Omega$)")
                self.canvas.draw()
                return

            x_idx = self.dd_eis_x.currentIndex()
            y_idx = self.dd_eis_y.currentIndex()
            x_label = self.dd_eis_x.currentText()
            y_label = self.dd_eis_y.currentText()
            total_lines = len(files)

            if "3D Waterfall Point-Line" in style and total_lines >= 3:
                self.fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
                self.ax = self.fig.add_subplot(111, projection='3d')
                
                for idx, fpath in enumerate(files):
                    try:
                        data = np.loadtxt(fpath, delimiter=',' if fpath.endswith('.csv') else None)
                        v = {0:data[:,0], 1:data[:,1], 2:data[:,2], 3:np.hypot(data[:,1], data[:,2]), 4:np.degrees(np.arctan2(data[:,2], data[:,1])), 5:-data[:,2]}
                        line_color = plt.get_cmap(cmap_key)(idx / max(1, total_lines - 1))
                        
                        x_data = v[x_idx]
                        y_data = np.full_like(x_data, idx)
                        z_data = v[y_idx]
                        
                        self.ax.plot(x_data, y_data, z_data, linestyle='-', marker='o', 
                                     markersize=2.5, color=line_color, linewidth=1.2, alpha=0.8)
                    except: 
                        continue
                
                self.ax.set_zlabel(y_label, fontweight='bold')
                self._apply_scientific_grid(self.ax, f"EIS 3D Waterfall Profile ({total_lines} lines)", x_label, "Sequential Chronological Index", is_3d=True)
            else:
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                self.ax = self.fig.add_subplot(111)
                
                for idx, fpath in enumerate(files):
                    try:
                        data = np.loadtxt(fpath, delimiter=',' if fpath.endswith('.csv') else None)
                        v = {0:data[:,0], 1:data[:,1], 2:data[:,2], 3:np.hypot(data[:,1], data[:,2]), 4:np.degrees(np.arctan2(data[:,2], data[:,1])), 5:-data[:,2]}
                        line_color = plt.get_cmap(cmap_key)(idx / max(1, total_lines - 1))
                        self.ax.plot(v[x_idx], v[y_idx], '-', color=line_color, linewidth=1.5, alpha=0.8)
                    except: 
                        continue
                    
                if x_idx == 0: 
                    self.ax.set_xscale('log')
                if y_idx == 0: 
                    self.ax.set_yscale('log')
                self._apply_scientific_grid(self.ax, f"EIS Plane Curve Overlay ({total_lines} lines)", x_label, y_label, is_3d=False)
                
            self.canvas.draw()
            
        else: 
            drt_dir = self.edit_drt_dir.text()
            files = get_valid_output_drt_files(drt_dir)
            if not files:
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "DRT Result Preview", "$\\tau$ (s)", "$\\gamma$ ($\\Omega$)")
                self.canvas.draw()
                return

            x_col = self.dd_drt_x.currentText()
            y_col = self.dd_drt_y.currentText()

            all_data = []
            for fpath in files:
                try:
                    df = pd.read_csv(fpath)
                    if x_col in df.columns and y_col in df.columns:
                        all_data.append((df[x_col].values, df[y_col].values))
                except Exception:
                    continue

            valid_files_count = len(all_data)
            if valid_files_count == 0:
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "DRT Result Preview", x_col, y_col)
                self.canvas.draw()
                return

            x_vec = all_data[0][0]
            self.ax = self.fig.add_subplot(111)

            if "Plane Curve" in style:
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                for idx, (xv, yv) in enumerate(all_data):
                    line_color = plt.get_cmap(cmap_key)(idx / max(1, valid_files_count - 1))
                    self.ax.plot(xv, yv, '-', color=line_color, linewidth=1.5, alpha=0.8)
                
                if x_col in ["Tau_s", "Freq_Hz"]:
                    self.ax.set_xscale('log')
                self.ax.set_ylim(bottom=0)
                self._apply_scientific_grid(self.ax, f"DRT Plane Curves ({valid_files_count} lines)", x_col, y_col)
                
            elif "2D Map" in style:
                self.fig.subplots_adjust(left=0.15, right=0.82, top=0.92, bottom=0.15)
                
                z_matrix = np.zeros((valid_files_count, len(x_vec)))
                for idx, (_, yv) in enumerate(all_data):
                    z_matrix[idx, :] = yv
                    
                y_mesh_indices = np.arange(valid_files_count)
                X_mesh, Y_mesh = np.meshgrid(x_vec, y_mesh_indices)
                
                contour_plot = self.ax.contourf(X_mesh, Y_mesh, z_matrix, levels=100, cmap=cmap_key)
                
                cbar_ax = self.fig.add_axes([0.85, 0.15, 0.03, 0.77])
                cbar = self.fig.colorbar(contour_plot, cbar_ax)
                cbar.set_label(y_col, fontweight='bold')
                
                if x_col in ["Tau_s", "Freq_Hz"]:
                    self.ax.set_xscale('log')
                self._apply_scientific_grid(self.ax, "DRT 2D Contour Map", x_col, "Chronological Step Index (p -> n)")
                
            elif "Ridge Plot" in style:
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                
                max_peak = np.max([np.max(yv) for _, yv in all_data]) if len(all_data) > 0 else 1.0
                vertical_spacing = max_peak * 0.12  
                
                for idx in range(valid_files_count - 1, -1, -1):
                    xv, yv = all_data[idx]
                    y_base = idx * vertical_spacing
                    y_wave = yv + y_base
                    line_color = plt.get_cmap(cmap_key)(idx / max(1, valid_files_count - 1))
                    
                    self.ax.fill_between(xv, y_base, y_wave, facecolor=line_color, edgecolor='whitesmoke', linewidth=0.3, alpha=0.85, zorder=idx)
                    self.ax.plot(xv, y_wave, color='black', linewidth=0.8, alpha=0.9, zorder=idx + 0.5)
                    
                if x_col in ["Tau_s", "Freq_Hz"]:
                    self.ax.set_xscale('log')
                self._apply_scientific_grid(self.ax, "DRT Ridge Plot Profile", x_col, f"{y_col} + Cascade Offset")
                
            self.canvas.draw()

    def _handle_batch_drt(self):
        pre_dir = self.edit_pre_dir.text()
        target_files = get_valid_input_eis_files(pre_dir)
        
        if not target_files:
            QMessageBox.warning(self, "Warning", f"No valid EIS files (starting with 'EIS') found in {pre_dir}")
            return
            
        self.btn_run_drt.setEnabled(False)
        out_dir = self.edit_drt_dir.text()
        prefix = self.edit_drt_prefix.text()
        
        active_params = self.get_active_parameters()
        self.log_ready.emit(f"🚀 启动大批量自动化求解管线，识别到有效 EIS 谱图: {len(target_files)} 组...")
        
        self.worker = BatchDRTWorker(target_files, out_dir, prefix, active_params)
        self.worker.progress.connect(lambda c, t, f: self.log_ready.emit(f"[{c}/{t}] 求解并评估置信区间: {f}"))
        self.worker.error.connect(lambda e: self.log_ready.emit(f"Error: {e}"))
        self.worker.finished.connect(self._on_batch_drt_finished)
        self.worker.start()

    def _on_batch_drt_finished(self, success_count, summary_path):
        self.btn_run_drt.setEnabled(True)
        self.log_ready.emit(f"✅ 批量阻抗解卷积与分峰追踪完毕。成功输出谱图数: {success_count}")
        self.log_ready.emit(f"📊 批量汇总报告保存至: {summary_path}")
        QMessageBox.information(
            self, "Complete", 
            f"批量拟合与分峰追踪已成功完成！\n\n• 成功处理谱图数: {success_count}\n• 汇总大表保存路径:\n{summary_path}"
        )