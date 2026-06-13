# modules/drt_batch.py
import os
import sys
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QGridLayout)
from PyQt6.QtCore import pyqtSignal, Qt, QThread
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

class BatchDRTWorker(QThread):
    """
    异步执行大批量电化学阻抗谱文件计算的批处理后台流水线
    直接调用内置高性能自适应求解引擎，参数完全由前端或配置文件透传
    """
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(int)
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
            
            for i, filepath in enumerate(self.files):
                filename = os.path.basename(filepath)
                self.progress.emit(i + 1, total, filename)
                
                try:
                    delim = ',' if filepath.endswith('.csv') else None
                    data = np.loadtxt(filepath, delimiter=delim)
                    
                    import core.math_engine as eng
                    drt_result = eng.run_internal_batch_drt(data, self.params)

                    if drt_result is not None:
                        name_no_ext = os.path.splitext(filename)[0]
                        save_name = f"{self.prefix}-{name_no_ext}.csv" if self.prefix else f"{name_no_ext}_DRT.csv"
                        save_path = os.path.join(self.out_dir, save_name)
                        
                        header = "Freq_Hz,Tau_s,Gamma_Ohm"
                        np.savetxt(save_path, drt_result, delimiter=',', header=header, comments='', fmt='%.8e')
                        success_count += 1
                        
                except Exception as file_error:
                    self.error.emit(f"文件 {filename} 处理失败: {str(file_error)}")
                    continue
                
            self.finished.emit(success_count)
            
        except Exception as e:
            self.error.emit(f"流水线终止错误: {str(e)}")


class ModDrtBatch(QWidget):
    """大批量电化学阻抗谱(EIS)管线式自动化处理与单视窗自适应高宽比多谱图叠加可视化模块"""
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
        
        # --- 1. Raw EIS Data Input ---
        grp_input = QGroupBox("1. Raw EIS Data Input")
        lay_input = QVBoxLayout(grp_input)
        self.lbl_files = QLabel("No files selected.")
        self.lbl_files.setStyleSheet("color: gray;")
        self.btn_load = QPushButton("📂 Select Raw Data Files...")
        self.btn_load.clicked.connect(self._handle_load_files)
        lay_input.addWidget(self.lbl_files)
        lay_input.addWidget(self.btn_load)
        left_layout.addWidget(grp_input)
        
        # --- 2. Preprocessing & Extraction ---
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
        
        # --- 3. Batch DRT Inversion ---
        grp_drt = QGroupBox("3. Batch DRT Inversion")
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
        self.btn_load_params = QPushButton("📥 Load Config (.txt)")
        self.btn_load_params.clicked.connect(self._load_params)
        hb_drt_opt.addWidget(QLabel("Prefix:"))
        hb_drt_opt.addWidget(self.edit_drt_prefix)
        hb_drt_opt.addWidget(self.btn_load_params)
        lay_drt.addLayout(hb_drt_opt)
        
        self.lbl_param_status = QLabel("Parameter Status: Syncing with Single DRT Settings (Real-time)")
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
        drt_cols = ["Freq_Hz", "Tau_s", "Gamma_Ohm"]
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
        
        # ==========================================
        # 右侧独立集成单视窗组件 (精简紧凑型控制面板)
        # ==========================================
        right_layout = QVBoxLayout(self.plot_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(8)
        
        # 精简格栅化布局控制台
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
        """动态更新显示选项：实现 EIS 与 DRT 特有表现形态的精准阻断分流"""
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
        file, _ = QFileDialog.getOpenFileName(self, "Select Parameter Config", "", "Text Files (*.txt)")
        if not file: return
        try:
            params_dict = {}
            with open(file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith(('%', '#')): continue
                    if '=' in line:
                        key, val_str = line.split('=', 1)
                        key = key.strip()
                        val_str = val_str.strip()
                        if val_str.lower() == 'true': val = True
                        elif val_str.lower() == 'false': val = False
                        else:
                            try: val = float(val_str) if '.' in val_str else int(val_str)
                            except ValueError: val = val_str
                        params_dict[key] = val
                        
            self.drt_params = params_dict
            self.lbl_param_status.setText(f"Parameter Status: Overridden [{os.path.basename(file)}]")
            self.lbl_param_status.setStyleSheet("color: #D95319; font-size: 11px; font-weight: bold;")
            self.log_ready.emit(f"✅ 成功加载外部配置，覆盖默认参数规则 (Manual Override active)")
        except Exception as e:
            QMessageBox.critical(self, "Parse Error", f"Failed to parse config file: {e}")

    def get_active_parameters(self) -> dict:
        if self.drt_params:
            return self.drt_params

        main_win = self.window()
        single_mod = None
        if hasattr(main_win, 'module_cache'):
            for inst in main_win.module_cache.values():
                if inst.__class__.__name__ == 'ModDrtSingle':
                    single_mod = inst
                    break

        if single_mod and hasattr(single_mod, 'ctrl_panel'):
            ui = single_mod.ctrl_panel
            return {
                'Use_GCV': ui.cb_gcv.isChecked(),
                'Manual_Lambda': ui.spin_lam.value(),
                'Grid_Density': ui.spin_density.value(),
                'Tau_Ext': ui.spin_tau_ext.value(),
                'Use_Edge': ui.cb_edge.isChecked() if hasattr(ui, 'cb_edge') else True,
                'Data_Used': ui.dd_data.currentText(),
                'Reg_Kernel': ui.dd_kernel.currentText() if hasattr(ui, 'dd_kernel') else 'Standard L2',
                'Sparsity_Alpha': ui.spin_alpha.value() if hasattr(ui, 'spin_alpha') else 0.15,
                'Deriv_Order': ui.dd_deriv.currentText() if hasattr(ui, 'dd_deriv') else '2nd-order'
            }
        else:
            return {
                'Use_GCV': True, 'Manual_Lambda': 0.001, 'Grid_Density': 20, 'Tau_Ext': 1000.0,
                'Use_Edge': True, 'Data_Used': 'Combined Re-Im Data', 'Reg_Kernel': 'Standard L2',
                'Sparsity_Alpha': 0.15, 'Deriv_Order': '2nd-order'
            }

    def _handle_load_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Raw EIS Files", "", "Data Files (*.txt *.csv *.xls);;All Files (*)")
        if files:
            self.raw_files = files
            self.lbl_files.setText(f"{len(files)} files selected.")
            self.lbl_files.setStyleSheet("color: black; font-weight: bold;")
            self.log_ready.emit(f"Loaded {len(files)} raw data files.")

    def _handle_preprocessing(self):
        if not self.raw_files:
            QMessageBox.warning(self, "Warning", "Please load raw files first.")
            return
        
        out_dir = self.edit_pre_dir.text()
        if not os.path.exists(out_dir): os.makedirs(out_dir)
        
        prefix = self.edit_pre_prefix.text().strip()
        ext = self.dd_pre_ext.currentText()
        delimiter = ',' if ext == '.csv' else '\t'
        
        success_count = 0
        for fp in self.raw_files:
            try:
                try: data = np.loadtxt(fp)
                except: data = np.loadtxt(fp, delimiter=',')
                    
                if data.ndim == 2 and data.shape[1] >= 3:
                    base_name = os.path.splitext(os.path.basename(fp))[0]
                    new_name = f"{prefix}-{base_name}{ext}" if prefix else f"{base_name}{ext}"
                    np.savetxt(os.path.join(out_dir, new_name), data[:, :3], delimiter=delimiter, fmt='%.8e')
                    success_count += 1
            except: continue
                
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
        """核心渲染引擎：颜色渐变严格依据曲线文件编号的归一化路由(idx / total_lines)"""
        self.fig.clear()
        
        current_mode = self.dd_panel_view.currentText()
        style = self.dd_render_style.currentText()
        cmap_key = self.dd_cmap.currentData()
        
        if not style: return 

        if current_mode == "EIS Data Overlay":
            # ==========================================
            # 1. EIS 原始数据渲染流
            # ==========================================
            pre_dir = self.edit_pre_dir.text()
            if not os.path.exists(pre_dir):
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "EIS Data Preview", "Z' ($\\Omega$)", "-Z'' ($\\Omega$)")
                self.canvas.draw()
                return
            files = sorted([f for f in os.listdir(pre_dir) if f.endswith(('.txt', '.csv'))])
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
                # 选项 A：真正的 3D 瀑布点线图 (颜色按文件编号由蓝到红渐变，每条线自身颜色统一)
                self.fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
                self.ax = self.fig.add_subplot(111, projection='3d')
                
                for idx, fname in enumerate(files):
                    try:
                        data = np.loadtxt(os.path.join(pre_dir, fname), delimiter=',' if fname.endswith('.csv') else None)
                        v = {0:data[:,0], 1:data[:,1], 2:data[:,2], 3:np.hypot(data[:,1], data[:,2]), 4:np.degrees(np.arctan2(data[:,2], data[:,1])), 5:-data[:,2]}
                        
                        # === 核心修改：色彩映射完全由曲线的编号 idx 归一化决定 ===
                        line_color = plt.get_cmap(cmap_key)(idx / max(1, total_lines - 1))
                        
                        x_data = v[x_idx]
                        y_data = np.full_like(x_data, idx)  # Y轴代表曲线编号
                        z_data = v[y_idx]
                        
                        self.ax.plot(x_data, y_data, z_data, linestyle='-', marker='o', 
                                     markersize=2.5, color=line_color, linewidth=1.2, alpha=0.8)
                    except: continue
                
                self.ax.set_zlabel(y_label, fontweight='bold')
                self._apply_scientific_grid(self.ax, f"EIS 3D Waterfall Profile ({total_lines} lines)", x_label, "Batch Process Index", is_3d=True)
            else:
                # 选项 B：平面曲线 (2D叠图，颜色仍按编号 idx 从蓝到红渐变)
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                self.ax = self.fig.add_subplot(111)
                
                for idx, fname in enumerate(files):
                    try:
                        data = np.loadtxt(os.path.join(pre_dir, fname), delimiter=',' if fname.endswith('.csv') else None)
                        v = {0:data[:,0], 1:data[:,1], 2:data[:,2], 3:np.hypot(data[:,1], data[:,2]), 4:np.degrees(np.arctan2(data[:,2], data[:,1])), 5:-data[:,2]}
                        
                        # === 核心修改：色彩映射完全由曲线的编号 idx 归一化决定 ===
                        line_color = plt.get_cmap(cmap_key)(idx / max(1, total_lines - 1))
                        
                        self.ax.plot(v[x_idx], v[y_idx], '-', color=line_color, linewidth=1.5, alpha=0.8)
                    except: continue
                    
                if x_idx == 0: self.ax.set_xscale('log')
                if y_idx == 0: self.ax.set_yscale('log')
                self._apply_scientific_grid(self.ax, f"EIS Plane Curve Overlay ({total_lines} lines)", x_label, y_label, is_3d=False)
                
            self.canvas.draw()
            
        else: 
            # ==========================================
            # 2. DRT 结果谱图渲染流
            # ==========================================
            drt_dir = self.edit_drt_dir.text()
            if not os.path.exists(drt_dir):
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "DRT Result Preview", "$\\tau$ (s)", "$\\gamma$ ($\\Omega$)")
                self.canvas.draw()
                return
            files = sorted([f for f in os.listdir(drt_dir) if f.endswith('.csv')])
            if not files:
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "DRT Result Preview", "$\\tau$ (s)", "$\\gamma$ ($\\Omega$)")
                self.canvas.draw()
                return

            x_idx = self.dd_drt_x.currentIndex()
            y_idx = self.dd_drt_y.currentIndex()
            x_label = self.dd_drt_x.currentText()
            y_label = self.dd_drt_y.currentText()

            all_data = []
            valid_files_count = 0
            for fname in files:
                try:
                    mat = np.genfromtxt(os.path.join(drt_dir, fname), delimiter=',', skip_header=1)
                    if mat.ndim == 1: mat = mat.reshape(1, -1)
                    all_data.append(mat)
                    valid_files_count += 1
                except: continue

            if valid_files_count == 0:
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "DRT Result Preview", "$\\tau$ (s)", "$\\gamma$ ($\\Omega$)")
                self.canvas.draw()
                return

            x_vec = all_data[0][:, x_idx]
            self.ax = self.fig.add_subplot(111)

            if "Plane Curve" in style:
                # 样式 1：平面曲线 (颜色完全按编号从蓝到红渐变)
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                for idx, mat in enumerate(all_data):
                    # === 核心修改：色彩映射完全由曲线的编号 idx 归一化决定 ===
                    line_color = plt.get_cmap(cmap_key)(idx / max(1, valid_files_count - 1))
                    self.ax.plot(mat[:, x_idx], mat[:, y_idx], '-', color=line_color, linewidth=1.5, alpha=0.8)
                if x_idx < 2: self.ax.set_xscale('log')
                self._apply_scientific_grid(self.ax, f"DRT Plane Curves ({valid_files_count} lines)", x_label, y_label)
                
            elif "2D Map" in style:
                # 样式 2：二维图 (等高线云图，颜色本身代表 Gamma 强度，其纵轴自然表现为编号扩展)
                self.fig.subplots_adjust(left=0.15, right=0.82, top=0.92, bottom=0.15)
                
                z_matrix = np.zeros((valid_files_count, len(x_vec)))
                for idx, mat in enumerate(all_data):
                    z_matrix[idx, :] = mat[:, y_idx]
                    
                y_mesh_indices = np.arange(valid_files_count)
                X_mesh, Y_mesh = np.meshgrid(x_vec, y_mesh_indices)
                
                contour_plot = self.ax.contourf(X_mesh, Y_mesh, z_matrix, levels=100, cmap=cmap_key)
                
                cbar_ax = self.fig.add_axes([0.85, 0.15, 0.03, 0.77])
                cbar = self.fig.colorbar(contour_plot, cbar_ax)
                cbar.set_label(y_label, fontweight='bold')
                
                if x_idx < 2: self.ax.set_xscale('log')
                self._apply_scientific_grid(self.ax, f"DRT 2D Contour Map", x_label, "Batch Process Sequence Index")
                
            elif "Ridge Plot" in style:
                # 样式 3：3D 悬浮山脉图 (每座山脊拥有一致颜色，且颜色随编号 idx 从蓝到红演变)
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                
                max_peak = np.max([np.max(m[:, y_idx]) for m in all_data]) if len(all_data) > 0 else 1.0
                vertical_spacing = max_peak * 0.12  
                
                for idx in range(valid_files_count - 1, -1, -1):
                    mat = all_data[idx]
                    y_base = idx * vertical_spacing
                    y_wave = mat[:, y_idx] + y_base
                    
                    # === 核心修改：色彩映射完全由曲线的编号 idx 归一化决定 ===
                    line_color = plt.get_cmap(cmap_key)(idx / max(1, valid_files_count - 1))
                    
                    self.ax.fill_between(mat[:, x_idx], y_base, y_wave, facecolor=line_color, edgecolor='whitesmoke', linewidth=0.3, alpha=0.85, zorder=idx)
                    self.ax.plot(mat[:, x_idx], y_wave, color='black', linewidth=0.8, alpha=0.9, zorder=idx + 0.5)
                    
                if x_idx < 2: self.ax.set_xscale('log')
                self._apply_scientific_grid(self.ax, f"DRT Ridge Plot Profile", x_label, f"{y_label} + Cascad Offset")
                
            self.canvas.draw()

    def _handle_batch_drt(self):
        pre_dir = self.edit_pre_dir.text()
        if not os.path.exists(pre_dir):
            QMessageBox.warning(self, "Warning", "Preprocessing directory does not exist.")
            return
            
        target_files = [os.path.join(pre_dir, f) for f in os.listdir(pre_dir) if f.endswith(('.csv', '.txt'))]
        if not target_files:
            QMessageBox.warning(self, "Warning", f"No data found in {pre_dir}")
            return
            
        self.btn_run_drt.setEnabled(False)
        out_dir = self.edit_drt_dir.text()
        prefix = self.edit_drt_prefix.text()
        
        active_params = self.get_active_parameters()
        self.log_ready.emit(f"🚀 启动大批量自动化求解管线，挂载约束项数: {len(active_params)}...")
        
        self.worker = BatchDRTWorker(target_files, out_dir, prefix, active_params)
        self.worker.progress.connect(lambda c, t, f: self.log_ready.emit(f"[{c}/{t}] 反演归档中: {f}"))
        self.worker.error.connect(lambda e: self.log_ready.emit(f"Error: {e}"))
        self.worker.finished.connect(self._on_batch_drt_finished)
        self.worker.start()

    def _on_batch_drt_finished(self, success_count):
        self.btn_run_drt.setEnabled(True)
        self.log_ready.emit(f"✅ 批量阻抗解卷积处理完毕。成功输出谱图数: {success_count}")
        QMessageBox.information(self, "Complete", f"Batch processed successfully: {success_count} files.")