# modules/insitu_gcd.py
import os
import re
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTableWidget, QTableWidgetItem, 
                             QHeaderView, QCheckBox)
from PyQt6.QtCore import pyqtSignal
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class ModInSituGcd(QWidget):
    """原位 EIS 测试过程分段 GCD 数据智能重构与拼接模块"""
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.raw_files = []
        self.merged_df = None
        self.plot_panel = QWidget()
        self._init_ui()
        self._init_plot_panel()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # 1. 文件导入与排序识别组
        grp_files = QGroupBox("1. In-Situ GCD Data Input")
        lay_files = QVBoxLayout(grp_files)
        lay_files.setSpacing(6)

        self.btn_select_dir = QPushButton("📂 Select GCD Folder (Auto Scan)")
        self.btn_select_dir.setStyleSheet("font-weight: bold;")
        self.btn_select_dir.clicked.connect(self._handle_select_folder)
        lay_files.addWidget(self.btn_select_dir)

        self.btn_select_files = QPushButton("📄 Select Files Manually...")
        self.btn_select_files.clicked.connect(self._handle_select_files)
        lay_files.addWidget(self.btn_select_files)

        self.chk_include_align = QCheckBox("Include Align Segment (对齐段)")
        self.chk_include_align.setChecked(True)
        lay_files.addWidget(self.chk_include_align)

        # 文件列表表格
        self.table_files = QTableWidget()
        self.table_files.setColumnCount(3)
        self.table_files.setHorizontalHeaderLabels(["Order", "Type", "Filename"])
        self.table_files.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table_files.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table_files.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table_files.setMaximumHeight(180)
        lay_files.addWidget(self.table_files)

        layout.addWidget(grp_files)

        # 2. 物理与电化学换算参数
        grp_params = QGroupBox("2. Parameters & Mass")
        lay_params = QVBoxLayout(grp_params)

        hb_mass = QHBoxLayout()
        hb_mass.addWidget(QLabel("Active Mass (mg):"))
        self.spin_mass = QDoubleSpinBox()
        self.spin_mass.setRange(0.0001, 1000.0)
        self.spin_mass.setValue(1.0)
        self.spin_mass.setDecimals(4)
        hb_mass.addWidget(self.spin_mass)
        lay_params.addLayout(hb_mass)

        hb_curr = QHBoxLayout()
        hb_curr.addWidget(QLabel("Manual Current (A):"))
        self.spin_curr = QDoubleSpinBox()
        self.spin_curr.setRange(0.0, 10.0)
        self.spin_curr.setDecimals(7)
        self.spin_curr.setValue(0.0)
        self.spin_curr.setToolTip("设为 0 时系统会自动从 CHI 文件头中解析 Current")
        hb_curr.addWidget(self.spin_curr)
        lay_params.addLayout(hb_curr)

        layout.addWidget(grp_params)

        # 3. 拼接与重构操作
        grp_action = QGroupBox("3. Processing & Export")
        lay_action = QVBoxLayout(grp_action)

        self.btn_process = QPushButton("⚡ Reconstruct Full GCD Profile")
        self.btn_process.setMinimumHeight(36)
        self.btn_process.setStyleSheet("background-color: #2E7D32; color: white; font-weight: bold; font-size: 13px;")
        self.btn_process.clicked.connect(self._reconstruct_gcd)
        lay_action.addWidget(self.btn_process)

        self.btn_export = QPushButton("💾 Export Reconstructed Curve (.csv / .xlsx)")
        self.btn_export.setStyleSheet("background-color: #5E81AC; color: white; font-weight: bold;")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_merged_data)
        lay_action.addWidget(self.btn_export)

        layout.addWidget(grp_action)
        layout.addStretch()

    def _init_plot_panel(self):
        plot_layout = QVBoxLayout(self.plot_panel)
        plot_layout.setContentsMargins(10, 10, 10, 10)
        plot_layout.setSpacing(6)

        hb_ctrl = QHBoxLayout()
        hb_ctrl.addWidget(QLabel("<b>X-Axis Display:</b>"))
        self.dd_x_axis = QComboBox()
        self.dd_x_axis.addItems(["Time (Hours)", "Time (Seconds)", "Specific Capacity (mAh/g)", "Capacity (mAh)"])
        self.dd_x_axis.currentTextChanged.connect(self._refresh_plot)
        hb_ctrl.addWidget(self.dd_x_axis)
        hb_ctrl.addStretch()
        plot_layout.addLayout(hb_ctrl)

        self.fig = Figure()
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        plot_layout.addWidget(self.canvas)
        self._apply_scientific_grid()

    def _apply_scientific_grid(self):
        self.ax.grid(True, which='major', color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        self.ax.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.2)
        for spine in self.ax.spines.values():
            spine.set_linewidth(1.0)
        self.canvas.draw()

    def _parse_gcd_sort_key(self, filepath: str) -> tuple:
        fname = os.path.basename(filepath).lower()
        if "align" in fname:
            return (0, 0)
        
        match_p = re.search(r'gcd-p-(\d+)', fname)
        if match_p:
            return (1, int(match_p.group(1)))
            
        match_n = re.search(r'gcd-n-(\d+)', fname)
        if match_n:
            return (2, int(match_n.group(1)))
            
        return (3, fname)

    def _update_file_table(self):
        self.table_files.setRowCount(len(self.raw_files))
        for row, fp in enumerate(self.raw_files):
            fname = os.path.basename(fp)
            key = self._parse_gcd_sort_key(fp)
            seg_type = "Align (初始对齐)" if key[0] == 0 else (f"Charge #{key[1]}" if key[0] == 1 else (f"Discharge #{key[1]}" if key[0] == 2 else "Unknown"))
            
            self.table_files.setItem(row, 0, QTableWidgetItem(str(row + 1)))
            self.table_files.setItem(row, 1, QTableWidgetItem(seg_type))
            self.table_files.setItem(row, 2, QTableWidgetItem(fname))

    def _handle_select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select In-Situ GCD Data Directory", os.getcwd())
        if not folder:
            return
        
        all_files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.txt', '.csv', '.dat')) and 'gcd' in f.lower()]
        if not all_files:
            QMessageBox.warning(self, "No Files Found", "所选文件夹内未检测到包含 'gcd' 标识的文本数据文件！")
            return
            
        self.raw_files = sorted(all_files, key=self._parse_gcd_sort_key)
        self._update_file_table()
        self.log_ready.emit(f"✅ 成功扫描并排序 {len(self.raw_files)} 个原位 GCD 分段文件。")

    def _handle_select_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select GCD Files", "", "Data Files (*.txt *.csv *.dat);;All Files (*)")
        if not files:
            return
        self.raw_files = sorted(files, key=self._parse_gcd_sort_key)
        self._update_file_table()
        self.log_ready.emit(f"✅ 手动加载并排序 {len(self.raw_files)} 个分段文件。")

    def _read_chi_gcd_file(self, filepath: str) -> tuple:
        extracted_current = None
        data_lines = []
        is_data_section = False

        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue

                if "Current (A)" in line_str and "=" in line_str:
                    try:
                        extracted_current = float(line_str.split("=")[-1].strip())
                    except ValueError:
                        pass

                if "Time/sec" in line_str or "Potential/V" in line_str:
                    is_data_section = True
                    continue

                if is_data_section:
                    parts = line_str.replace(',', ' ').split()
                    try:
                        if len(parts) >= 2:
                            t = float(parts[0])
                            v = float(parts[1])
                            data_lines.append((t, v))
                    except ValueError:
                        continue

        if not data_lines:
            try:
                arr = np.loadtxt(filepath, comments=('#', '%'), delimiter=',' if filepath.endswith('.csv') else None)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    data_lines = list(zip(arr[:, 0], arr[:, 1]))
            except Exception:
                pass

        return extracted_current, np.array(data_lines)

    def _reconstruct_gcd(self):
        if not self.raw_files:
            QMessageBox.warning(self, "Warning", "请先加载 GCD 分段文件！")
            return

        include_align = self.chk_include_align.isChecked()
        mass_g = self.spin_mass.value() / 1000.0
        manual_curr = self.spin_curr.value()

        time_cum = 0.0
        cap_cum = 0.0
        all_dfs = []

        for idx, fp in enumerate(self.raw_files):
            key = self._parse_gcd_sort_key(fp)
            if key[0] == 0 and not include_align:
                continue

            curr, data = self._read_chi_gcd_file(fp)
            if data is None or len(data) == 0:
                continue

            eff_current = manual_curr if manual_curr > 0 else (curr if curr is not None and curr > 0 else 1e-4)

            t_local = data[:, 0]
            voltage = data[:, 1]
            n_pts = len(t_local)

            # 核心修复：严谨计算 delta_t，确保维度严格等于 n_pts
            if n_pts == 1:
                delta_t = np.array([t_local[0]])
            else:
                delta_t = np.empty(n_pts)
                delta_t[0] = t_local[0]
                delta_t[1:] = np.diff(t_local)

            t_global = t_local + time_cum

            # 容量 (mAh) = I(A) * dt(s) / 3.6
            segment_cap_step_mah = (eff_current * delta_t) / 3.6
            segment_cap_mah = np.cumsum(segment_cap_step_mah) + cap_cum
            spec_cap_mah_g = segment_cap_mah / mass_g

            seg_label = "Align" if key[0] == 0 else (f"Charge_{key[1]}" if key[0] == 1 else f"Discharge_{key[1]}")

            df_seg = pd.DataFrame({
                'Time_s': t_global,
                'Time_h': t_global / 3600.0,
                'Voltage_V': voltage,
                'Capacity_mAh': segment_cap_mah,
                'Spec_Capacity_mAh_g': spec_cap_mah_g,
                'Segment': seg_label,
                'File': os.path.basename(fp)
            })

            all_dfs.append(df_seg)
            time_cum = t_global[-1]
            cap_cum = segment_cap_mah[-1]

        if not all_dfs:
            QMessageBox.critical(self, "Error", "未成功解析到有效数据，请检查文件格式！")
            return

        self.merged_df = pd.concat(all_dfs, ignore_index=True)
        self.btn_export.setEnabled(True)
        self._refresh_plot()
        self.log_ready.emit(f"✅ 全过程 GCD 曲线重构完毕：累计时长 {time_cum/3600.0:.2f} h, 数据点数 {len(self.merged_df)}。")

    def _refresh_plot(self):
        if self.merged_df is None:
            return

        self.ax.clear()
        mode = self.dd_x_axis.currentText()

        if mode == "Time (Hours)":
            x_label = "Time (h)"
        elif mode == "Time (Seconds)":
            x_label = "Time (s)"
        elif mode == "Specific Capacity (mAh/g)":
            x_label = "Specific Capacity (mAh/g)"
        else:
            x_label = "Capacity (mAh)"

        for seg_name, group in self.merged_df.groupby('Segment', sort=False):
            if "Charge" in seg_name:
                color = '#D95319'
            elif "Discharge" in seg_name:
                color = '#0072BD'
            else:
                color = '#7E2F8E'
                
            if mode == "Time (Hours)":
                gx = group['Time_h']
            elif mode == "Time (Seconds)":
                gx = group['Time_s']
            elif mode == "Specific Capacity (mAh/g)":
                gx = group['Spec_Capacity_mAh_g']
            else:
                gx = group['Capacity_mAh']

            self.ax.plot(gx, group['Voltage_V'], color=color, linewidth=1.5, label=seg_name if seg_name in ["Align", "Charge_1", "Discharge_1"] else None)

        self.ax.set_title("Reconstructed Full In-Situ EIS-GCD Profile", fontweight='bold')
        self.ax.set_xlabel(x_label, fontweight='bold')
        self.ax.set_ylabel("Voltage (V)", fontweight='bold')
        self._apply_scientific_grid()

    def _export_merged_data(self):
        if self.merged_df is None:
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Reconstructed GCD", "InSitu_Full_GCD.xlsx", "Excel Files (*.xlsx);;CSV Files (*.csv)"
        )
        if not file_path:
            return

        try:
            if file_path.endswith('.xlsx'):
                with pd.ExcelWriter(file_path) as writer:
                    self.merged_df.to_excel(writer, sheet_name='Full_GCD', index=False)
            else:
                self.merged_df.to_csv(file_path, index=False)

            self.log_ready.emit(f"✅ 完整 GCD 数据已导出至: {os.path.basename(file_path)}")
            QMessageBox.information(self, "Success", f"全过程 GCD 数据导出成功！\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"导出失败: {e}")