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
import matplotlib.pyplot as plt

def parse_sort_key(filename: str):
    """提取充放电标识 (p/n) 与序号，确保物理测试时序对齐"""
    fname = os.path.basename(filename).strip()
    match = re.search(r'(?:gcd|eis)[\-_]?([pn])?[\-_]?(\d+)', fname, re.IGNORECASE)
    if match:
        direction = match.group(1)
        num = int(match.group(2))
        dir_order = 0 if (direction and direction.lower() == 'p') else (1 if (direction and direction.lower() == 'n') else 2)
        return (0, dir_order, num, fname)
    num_match = re.search(r'(\d+)', fname)
    if num_match:
        return (1, 2, int(num_match.group(1)), fname)
    return (2, 2, 999999, fname)


class ModInSituGcd(QWidget):
    """批量原位中枢：负责原位分段GCD重构与批量DRT动力学阻抗演变曲线关联生成"""
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.raw_files = []
        self.merged_df = None
        self.drt_mapped_df = None
        self.drt_folder = None
        self.peak_columns = []
        self.peak_err_columns = []
        self.plot_panel = QWidget()
        self._init_ui()
        self._init_plot_panel()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # 1. GCD 分段数据扫描
        grp_files = QGroupBox("1. Batch In-Situ GCD Input")
        lay_files = QVBoxLayout(grp_files)
        lay_files.setSpacing(6)

        self.btn_select_dir = QPushButton("📂 Select GCD Folder (Auto Scan)")
        self.btn_select_dir.setStyleSheet("font-weight: bold;")
        self.btn_select_dir.clicked.connect(self._handle_select_folder)
        lay_files.addWidget(self.btn_select_dir)

        self.chk_include_align = QCheckBox("Include Align Segment (初始对齐段)")
        self.chk_include_align.setChecked(True)
        lay_files.addWidget(self.chk_include_align)

        self.table_files = QTableWidget()
        self.table_files.setColumnCount(3)
        self.table_files.setHorizontalHeaderLabels(["Order", "Type", "Filename"])
        self.table_files.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table_files.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table_files.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table_files.setMaximumHeight(160)
        lay_files.addWidget(self.table_files)

        layout.addWidget(grp_files)

        # 2. 批量 DRT 结果接入
        grp_drt_map = QGroupBox("2. Batch In-Situ DRT Results Link")
        lay_drt_map = QVBoxLayout(grp_drt_map)

        self.btn_select_drt_dir = QPushButton("📥 Link Batch DRT Output Folder...")
        self.btn_select_drt_dir.setStyleSheet("background-color: #0072BD; color: white; font-weight: bold;")
        self.btn_select_drt_dir.clicked.connect(self._handle_select_drt_folder)
        lay_drt_map.addWidget(self.btn_select_drt_dir)

        self.lbl_drt_status = QLabel("DRT Status: Unlinked")
        self.lbl_drt_status.setStyleSheet("color: gray; font-size: 11px;")
        lay_drt_map.addWidget(self.lbl_drt_status)

        layout.addWidget(grp_drt_map)

        # 3. 执行重构与演变生成
        grp_action = QGroupBox("3. Generate & Export Evolution")
        lay_action = QVBoxLayout(grp_action)

        self.btn_process = QPushButton("⚡ Generate In-Situ GCD & Impedance Evolution")
        self.btn_process.setMinimumHeight(38)
        self.btn_process.setStyleSheet("background-color: #2E7D32; color: white; font-weight: bold;")
        self.btn_process.clicked.connect(self._reconstruct_gcd)
        lay_action.addWidget(self.btn_process)

        self.btn_export = QPushButton("💾 Export Batch Evolution Report (.xlsx)")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_merged_data)
        lay_action.addWidget(self.btn_export)

        layout.addWidget(grp_action)
        layout.addStretch()

    def _init_plot_panel(self):
        plot_layout = QVBoxLayout(self.plot_panel)
        plot_layout.setContentsMargins(6, 6, 6, 6)
        plot_layout.setSpacing(4)

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("<b>Evolution Display:</b>"))
        self.dd_plot_mode = QComboBox()
        self.dd_plot_mode.addItems([
            "Full In-Situ GCD Profile", 
            "Individual Peaks Impedance Evolution",
            "Kinetic Impedance Evolution (Total & Components)", 
            "Kinetic Resistance Ratios (R_ct / R_pol Dominance)"
        ])
        self.dd_plot_mode.currentTextChanged.connect(self._refresh_plot)
        top_bar.addWidget(self.dd_plot_mode)

        self.chk_error_band = QCheckBox("Show 95% Confidence Band (误差带)")
        self.chk_error_band.setChecked(True)
        self.chk_error_band.stateChanged.connect(self._refresh_plot)
        top_bar.addWidget(self.chk_error_band)

        top_bar.addWidget(QLabel("<b>Global X-Axis:</b>"))
        self.dd_x_axis = QComboBox()
        self.dd_x_axis.addItems([
            "Voltage (Continuous Charge -> Discharge)",
            "Time (Hours)", 
            "Time (Seconds)"
        ])
        self.dd_x_axis.currentTextChanged.connect(self._refresh_plot)
        top_bar.addWidget(self.dd_x_axis)
        top_bar.addStretch()

        plot_layout.addLayout(top_bar)

        self.fig = Figure()
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        plot_layout.addWidget(self.canvas)
        self._apply_scientific_grid()

    def _apply_scientific_grid(self):
        self.fig.subplots_adjust(left=0.08, right=0.96, top=0.95, bottom=0.10)
        self.ax.grid(True, which='major', color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        self.ax.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.2)
        for spine in self.ax.spines.values():
            spine.set_linewidth(1.0)
        self.canvas.draw()

    def _update_file_table(self):
        self.table_files.setRowCount(len(self.raw_files))
        for row, fp in enumerate(self.raw_files):
            fname = os.path.basename(fp)
            key = parse_sort_key(fp)
            seg_type = "Align (初始对齐)" if "align" in fname.lower() else (f"Charge #{key[2]}" if key[1] == 0 else (f"Discharge #{key[2]}" if key[1] == 1 else "Segment"))
            self.table_files.setItem(row, 0, QTableWidgetItem(str(row + 1)))
            self.table_files.setItem(row, 1, QTableWidgetItem(seg_type))
            self.table_files.setItem(row, 2, QTableWidgetItem(fname))

    def _handle_select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select In-Situ GCD Data Directory", os.getcwd())
        if not folder:
            return
        all_files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.txt', '.csv', '.dat')) and 'gcd' in f.lower()]
        if not all_files:
            QMessageBox.warning(self, "No Files Found", "所选文件夹内未检测到包含 'gcd' 的文件！")
            return
        self.raw_files = sorted(all_files, key=parse_sort_key)
        self._update_file_table()
        self.log_ready.emit(f"✅ 批量模块已扫描并排序 {len(self.raw_files)} 个原位 GCD 分段文件。")

    def _handle_select_drt_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Batch DRT Output Directory", os.getcwd())
        if not folder:
            return
        csv_files = [f for f in os.listdir(folder) if f.endswith('.csv') and not f.startswith(('Batch', 'InSitu'))]
        if not csv_files and not os.path.exists(os.path.join(folder, "Batch_DRT_Summary_Report.xlsx")):
            QMessageBox.warning(self, "No DRT Files", "所选文件夹内未找到有效的 DRT 结果数据！")
            return
            
        self.drt_folder = folder
        self.lbl_drt_status.setText(f"Linked: {len(csv_files)} DRT profiles ready")
        self.lbl_drt_status.setStyleSheet("color: #2E7D32; font-weight: bold; font-size: 11px;")
        self.log_ready.emit(f"✅ 批量模块成功挂载 DRT 结果目录，就绪待匹配。")

    def _read_chi_gcd_file(self, filepath: str) -> np.ndarray:
        """从标准两列 CSV / TXT 文件中读取 (Time/sec, Potential/V) 数据"""
        data_lines = []
        is_data_section = False
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line_str = line.strip()
                if not line_str or line_str.startswith(('#', '%')):
                    continue
                if "time" in line_str.lower() or "potential" in line_str.lower() or "volt" in line_str.lower():
                    is_data_section = True
                    continue
                # 兼容无表头的纯数值文件
                parts = line_str.replace(',', ' ').split()
                try:
                    if len(parts) >= 2:
                        t_val = float(parts[0])
                        v_val = float(parts[1])
                        data_lines.append((t_val, v_val))
                except ValueError:
                    continue
        return np.array(data_lines)

    def _reconstruct_gcd(self):
        if not self.raw_files:
            QMessageBox.warning(self, "Warning", "请先加载 GCD 分段文件！")
            return

        include_align = self.chk_include_align.isChecked()
        time_cum = 0.0
        all_dfs = []

        for idx, fp in enumerate(self.raw_files):
            fname = os.path.basename(fp).lower()
            key = parse_sort_key(fp)
            if "align" in fname and not include_align:
                continue

            data = self._read_chi_gcd_file(fp)
            if data is None or len(data) == 0:
                continue

            t_local = data[:, 0]
            voltage = data[:, 1]
            n_pts = len(t_local)

            # 消除分段计时器归零引起的断层，进行物理绝对时间累加
            t_global = t_local + time_cum
            seg_label = "Align" if "align" in fname else (f"Charge_{key[2]}" if key[1] == 0 else f"Discharge_{key[2]}")

            all_dfs.append(pd.DataFrame({
                'Time_s': t_global,
                'Time_h': t_global / 3600.0,
                'Voltage_V': voltage,
                'Segment': seg_label,
                'File': os.path.basename(fp)
            }))
            time_cum = t_global[-1]

        if not all_dfs:
            QMessageBox.critical(self, "Error", "未成功解析到 GCD 数据！")
            return

        self.merged_df = pd.concat(all_dfs, ignore_index=True)

        if self.drt_folder:
            self._link_drt_peak_evolution()

        self.btn_export.setEnabled(True)
        self._refresh_plot()
        self.log_ready.emit(f"⚡ 批量模块：原位 GCD 轨迹与阻抗演变数据重构完毕！")

    def _link_drt_peak_evolution(self):
        """核心匹配逻辑：严格按时序与段落绑定对应的电压与时间节点"""
        summary_xlsx = os.path.join(self.drt_folder, "Batch_DRT_Summary_Report.xlsx")
        records = []
        self.peak_columns = []
        self.peak_err_columns = []
        
        # 提取每段 GCD 的终止状态点（对应 EIS 测量的时刻）
        seg_groups = self.merged_df.groupby('Segment', sort=False).last().reset_index()

        if os.path.exists(summary_xlsx):
            try:
                df_sum = pd.read_excel(summary_xlsx)
                self.peak_columns = sorted([c for c in df_sum.columns if c.startswith('R_Peak_') and not c.endswith('_Err')],
                                           key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0)
                self.peak_err_columns = [f"{c}_Err" for c in self.peak_columns if f"{c}_Err" in df_sum.columns]
                
                for idx, row in df_sum.iterrows():
                    ref_seg = seg_groups.iloc[idx % len(seg_groups)]
                    r_inf = row.get('R_inf_Ohm', 0.0)
                    fname_str = str(row.get('Filename', ''))
                    is_discharge = ('-n-' in fname_str.lower() or '_n_' in fname_str.lower() or 'discharge' in str(ref_seg['Segment']).lower())

                    r_diff_phys = float(row.get('R_diff_phys_Ohm', 0.0))

                    if self.peak_columns:
                        r_pol = sum([row[c] for c in self.peak_columns]) + r_diff_phys
                        r_ct = row[self.peak_columns[0]] if len(self.peak_columns) == 1 else (row[self.peak_columns[1]] if len(self.peak_columns) > 1 else row[self.peak_columns[0]])
                        r_sei = row[self.peak_columns[0]] if len(self.peak_columns) > 1 else 0.0
                        r_diff = r_diff_phys if r_diff_phys > 1e-4 else (row[self.peak_columns[-1]] if len(self.peak_columns) > 2 else 0.0)
                    else:
                        r_pol = 1.0; r_ct = 0.5; r_sei = 0.2; r_diff = 0.3

                    ratio = (r_ct / r_pol) if r_pol > 1e-5 else 0.0

                    rec_item = {
                        'Point_Index': idx + 1,
                        'Is_Discharge': is_discharge,
                        'Segment': ref_seg['Segment'],
                        'Voltage_V': ref_seg['Voltage_V'],
                        'Time_s': ref_seg['Time_s'],
                        'Time_h': ref_seg['Time_h'],
                        'R_inf_Ohm': r_inf,
                        'R_Total_Pol_Ohm': r_pol,
                        'R_SEI_Ohm': r_sei,
                        'R_ct_Ohm': r_ct,
                        'R_diff_Ohm': r_diff,
                        'R_ct_Ratio': ratio,
                        'Source': row.get('Filename', f'Point_{idx+1}')
                    }
                    for pc in self.peak_columns:
                        rec_item[pc] = float(row.get(pc, 0.0))
                        rec_item[f'{pc}_Err'] = float(row.get(f'{pc}_Err', 0.0))

                    records.append(rec_item)

                if records:
                    self.drt_mapped_df = pd.DataFrame(records)
                    self.log_ready.emit(f"🔗 从汇总大表成功挂接 {len(self.drt_mapped_df)} 组动力学参数 (包含 {len(self.peak_columns)} 个独立分峰与 95% 置信带)！")
                    return
            except Exception as e:
                self.log_ready.emit(f"⚠️ 读取大表汇总失败 ({e})，切换为谱线安全模式。")

        # 方案 B: 独立谱图安全模式
        drt_files = [os.path.join(self.drt_folder, f) for f in os.listdir(self.drt_folder) if f.endswith('.csv') and not f.startswith(('Batch', 'InSitu'))]
        drt_files.sort(key=parse_sort_key)

        for idx, fp in enumerate(drt_files):
            try:
                df = pd.read_csv(fp)
                if 'Tau_s' not in df.columns or 'Gamma_Ohm' not in df.columns:
                    continue
                
                tau = df['Tau_s'].values
                gamma = np.maximum(df['Gamma_Ohm'].values, 0.0)
                d_ln_tau = np.log(tau[1]) - np.log(tau[0])

                r_total = float(np.sum(gamma) * d_ln_tau)
                r_sei = float(np.sum(gamma[tau < 5e-3]) * d_ln_tau)
                r_ct = float(np.sum(gamma[(tau >= 5e-3) & (tau < 2.0)]) * d_ln_tau)
                r_diff = float(np.sum(gamma[tau >= 2.0]) * d_ln_tau)

                ref_seg = seg_groups.iloc[idx % len(seg_groups)]
                fname_str = os.path.basename(fp).lower()
                is_discharge = ('-n-' in fname_str or '_n_' in fname_str or 'discharge' in str(ref_seg['Segment']).lower())
                ratio = (r_ct / r_total) if r_total > 1e-5 else 0.0

                records.append({
                    'Point_Index': idx + 1,
                    'Is_Discharge': is_discharge,
                    'Segment': ref_seg['Segment'],
                    'Voltage_V': ref_seg['Voltage_V'],
                    'Time_s': ref_seg['Time_s'],
                    'Time_h': ref_seg['Time_h'],
                    'R_inf_Ohm': 0.0,
                    'R_Total_Pol_Ohm': r_total,
                    'R_SEI_Ohm': r_sei,
                    'R_ct_Ohm': r_ct,
                    'R_diff_Ohm': r_diff,
                    'R_ct_Ratio': ratio,
                    'Source': os.path.basename(fp)
                })
            except Exception:
                continue

        if records:
            self.drt_mapped_df = pd.DataFrame(records)
            self.log_ready.emit(f"🔗 谱线安全积分挂接完成: 成功绑定 {len(self.drt_mapped_df)} 组充放电状态与特征阻抗！")

    def _render_continuous_voltage_axis(self, df_charge, df_discharge, v_min, v_max):
        """构建连续充放电闭环电压横坐标轴，并施加单调保底防止回折"""
        span = v_max - v_min
        x_charge = df_charge['Voltage_V'].values

        if len(df_discharge) > 0:
            raw_xd = 2.0 * v_max - df_discharge['Voltage_V'].values
            x_discharge = np.maximum.accumulate(raw_xd)
            for i in range(1, len(x_discharge)):
                if x_discharge[i] <= x_discharge[i - 1]:
                    x_discharge[i] = x_discharge[i - 1] + span * 0.008
        else:
            x_discharge = np.array([])

        major_steps = np.linspace(v_min, v_max, 5)
        ticks_charge = major_steps[:-1]
        labels_charge = [f"{v:.1f} V (C)" for v in ticks_charge]
        tick_peak = [v_max]
        label_peak = [f"{v_max:.1f} V (Peak)"]
        ticks_discharge = (2.0 * v_max - major_steps[:-1])[::-1]
        labels_discharge = [f"{v:.1f} V (D)" for v in major_steps[:-1][::-1]]

        all_ticks = np.concatenate([ticks_charge, tick_peak, ticks_discharge])
        all_labels = labels_charge + label_peak + labels_discharge

        self.ax.set_xticks(all_ticks)
        self.ax.set_xticklabels(all_labels, rotation=20, ha='right', fontsize=9)
        self.ax.set_xlim(v_min - span * 0.03, 2.0 * v_max - v_min + span * 0.03)
        self.ax.axvline(v_max, color='gray', linestyle=':', linewidth=1.2, alpha=0.7)
        return x_charge, x_discharge

    def _get_x_coords(self, df_charge, df_discharge, x_mode):
        """根据用户在界面的选择统一提取横坐标数据序列与轴标签"""
        if "Voltage" in x_mode:
            v_min = float(self.drt_mapped_df['Voltage_V'].min())
            v_max = float(self.drt_mapped_df['Voltage_V'].max())
            xc, xd = self._render_continuous_voltage_axis(df_charge, df_discharge, v_min, v_max)
            x_label = "Cell Potential / Voltage (V) [Continuous Charge -> Discharge]"
            is_voltage = True
        elif "Hours" in x_mode:
            xc = df_charge['Time_h'].values if len(df_charge) > 0 else np.array([])
            xd = df_discharge['Time_h'].values if len(df_discharge) > 0 else np.array([])
            x_label = "Testing Time (Hours)"
            is_voltage = False
        else:
            xc = df_charge['Time_s'].values if len(df_charge) > 0 else np.array([])
            xd = df_discharge['Time_s'].values if len(df_discharge) > 0 else np.array([])
            x_label = "Testing Time (Seconds)"
            is_voltage = False
        return xc, xd, x_label, is_voltage

    def _refresh_plot(self):
        if self.merged_df is None:
            return

        self.ax.clear()
        plot_view = self.dd_plot_mode.currentText()
        x_mode = self.dd_x_axis.currentText()
        show_err = self.chk_error_band.isChecked()

        # 1. 完整充放电 GCD 时序曲线
        if plot_view == "Full In-Situ GCD Profile":
            x_col = 'Time_h' if "Hours" in x_mode else ('Time_s' if "Seconds" in x_mode else 'Time_h')
            x_label = "Testing Time (Hours)" if "Hours" in x_mode else ("Testing Time (Seconds)" if "Seconds" in x_mode else "Testing Time (Hours)")
            
            for seg_name, group in self.merged_df.groupby('Segment', sort=False):
                color = '#D95319' if "Charge" in seg_name else ('#0072BD' if "Discharge" in seg_name else '#7E2F8E')
                self.ax.plot(group[x_col], group['Voltage_V'], color=color, linewidth=1.5, 
                             label=seg_name if seg_name in ["Align", "Charge_1", "Discharge_1", "Charge_2"] else None)

            self.ax.set_title("Reconstructed Full In-Situ GCD Chronological Profile", fontweight='bold')
            self.ax.set_xlabel(x_label, fontweight='bold')
            self.ax.set_ylabel("Cell Potential / Voltage (V)", fontweight='bold')

        # 2. 各分峰独立阻抗演变 (时间/电压自适应切换)
        elif "Individual Peaks" in plot_view:
            if self.drt_mapped_df is None or len(self.drt_mapped_df) == 0:
                self.ax.text(0.5, 0.5, "Please link batch DRT folder with deconvolution results.", 
                             ha='center', va='center', transform=self.ax.transAxes, color='gray', fontsize=12)
                self._apply_scientific_grid()
                return

            if not self.peak_columns:
                self.ax.text(0.5, 0.5, "No individual peak columns found in summary report.\nEnsure you applied peak deconvolution template in batch processing.", 
                             ha='center', va='center', transform=self.ax.transAxes, color='#D95319', fontsize=11, fontweight='bold')
                self._apply_scientific_grid()
                return

            df = self.drt_mapped_df
            df_charge = df[~df['Is_Discharge']].sort_values('Point_Index')
            df_discharge = df[df['Is_Discharge']].sort_values('Point_Index')

            xc, xd, x_label, is_v = self._get_x_coords(df_charge, df_discharge, x_mode)

            palette = ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00', '#A65628', '#F781BF', '#999999']
            markers = ['o', 's', '^', 'd', 'v', 'p', 'h', '*']

            for i, pcol in enumerate(self.peak_columns):
                p_label = pcol.replace('R_', '').replace('_', ' ')
                color = palette[i % len(palette)]
                marker = markers[i % len(markers)]
                err_col = f"{pcol}_Err"

                # 充电段 (实线 + 95% 置信带)
                if len(df_charge) > 0:
                    yc = df_charge[pcol].values
                    self.ax.plot(xc, yc, color=color, marker=marker, linewidth=1.6, markersize=5, label=f'{p_label}')
                    if show_err and err_col in df_charge.columns:
                        y_err_c = df_charge[err_col].values
                        self.ax.fill_between(xc, np.maximum(yc - y_err_c, 0), yc + y_err_c, color=color, alpha=0.15)

                # 放电段 (虚线 + 95% 置信带)
                if len(df_discharge) > 0:
                    yd = df_discharge[pcol].values
                    self.ax.plot(xd, yd, color=color, marker=marker, linewidth=1.4, markersize=4.5, linestyle='--')
                    if show_err and err_col in df_discharge.columns:
                        y_err_d = df_discharge[err_col].values
                        self.ax.fill_between(xd, np.maximum(yd - y_err_d, 0), yd + y_err_d, color=color, alpha=0.12)

                # 阶段平滑过渡连线
                if len(df_charge) > 0 and len(df_discharge) > 0:
                    self.ax.plot([xc[-1], xd[0]], [df_charge[pcol].iloc[-1], df_discharge[pcol].iloc[0]], color=color, linestyle=':', linewidth=1.0, alpha=0.7)

            self.ax.set_title("Deconvoluted Individual Peaks Kinetic Impedance Evolution", fontweight='bold')
            self.ax.set_xlabel(x_label, fontweight='bold')
            self.ax.set_ylabel("Peak Resistance (Ω)", fontweight='bold')
            self.ax.set_ylim(bottom=0)
            self.ax.legend(loc='upper right', frameon=True, fontsize=9)

        # 3. 总极化与特征分量演变 (时间/电压自适应切换)
        elif "Kinetic Impedance Evolution" in plot_view:
            if self.drt_mapped_df is None or len(self.drt_mapped_df) == 0:
                self.ax.text(0.5, 0.5, "Please link batch DRT folder to generate kinetic resistance evolution.", 
                             ha='center', va='center', transform=self.ax.transAxes, color='gray', fontsize=12)
                self._apply_scientific_grid()
                return

            df = self.drt_mapped_df
            df_charge = df[~df['Is_Discharge']].sort_values('Point_Index')
            df_discharge = df[df['Is_Discharge']].sort_values('Point_Index')

            xc, xd, x_label, is_v = self._get_x_coords(df_charge, df_discharge, x_mode)

            if len(df_charge) > 0:
                self.ax.plot(xc, df_charge['R_Total_Pol_Ohm'], color='#1E293B', marker='o', linewidth=1.8, markersize=5, label='R_pol (Total Polarization)')
                self.ax.plot(xc, df_charge['R_ct_Ohm'], color='#E11D48', marker='s', linewidth=1.5, markersize=4.5, label='R_ct (Charge Transfer)')
                self.ax.plot(xc, df_charge['R_SEI_Ohm'], color='#2563EB', marker='^', linewidth=1.5, markersize=4.5, label='R_SEI (Interphase Film)')
                self.ax.plot(xc, df_charge['R_diff_Ohm'], color='#059669', marker='d', linewidth=1.5, markersize=4.5, label='R_diff (Diffusion / FLW)')

            if len(df_discharge) > 0:
                self.ax.plot(xd, df_discharge['R_Total_Pol_Ohm'], color='#1E293B', marker='o', linewidth=1.8, markersize=5, linestyle='--')
                self.ax.plot(xd, df_discharge['R_ct_Ohm'], color='#E11D48', marker='s', linewidth=1.5, markersize=4.5, linestyle='--')
                self.ax.plot(xd, df_discharge['R_SEI_Ohm'], color='#2563EB', marker='^', linewidth=1.5, markersize=4.5, linestyle='--')
                self.ax.plot(xd, df_discharge['R_diff_Ohm'], color='#059669', marker='d', linewidth=1.5, markersize=4.5, linestyle='--')

            # 顶点单点连接
            if len(df_charge) > 0 and len(df_discharge) > 0:
                self.ax.plot([xc[-1], xd[0]], [df_charge['R_Total_Pol_Ohm'].iloc[-1], df_discharge['R_Total_Pol_Ohm'].iloc[0]], color='#1E293B', linewidth=1.5)
                self.ax.plot([xc[-1], xd[0]], [df_charge['R_ct_Ohm'].iloc[-1], df_discharge['R_ct_Ohm'].iloc[0]], color='#E11D48', linewidth=1.5)
                self.ax.plot([xc[-1], xd[0]], [df_charge['R_SEI_Ohm'].iloc[-1], df_discharge['R_SEI_Ohm'].iloc[0]], color='#2563EB', linewidth=1.5)
                self.ax.plot([xc[-1], xd[0]], [df_charge['R_diff_Ohm'].iloc[-1], df_discharge['R_diff_Ohm'].iloc[0]], color='#059669', linewidth=1.5)

            self.ax.set_title("In-Situ Kinetic Impedance Evolution", fontweight='bold')
            self.ax.set_xlabel(x_label, fontweight='bold')
            self.ax.set_ylabel("Resistance (Ω)", fontweight='bold')
            self.ax.set_ylim(bottom=0)
            self.ax.legend(loc='best')

        # 4. 电荷转移阻抗占比演变 (时间/电压自适应切换)
        elif "Kinetic Resistance Ratios" in plot_view:
            if self.drt_mapped_df is None or len(self.drt_mapped_df) == 0:
                return

            df = self.drt_mapped_df
            df_charge = df[~df['Is_Discharge']].sort_values('Point_Index')
            df_discharge = df[df['Is_Discharge']].sort_values('Point_Index')

            xc, xd, x_label, is_v = self._get_x_coords(df_charge, df_discharge, x_mode)

            if len(df_charge) > 0:
                yc = df_charge['R_ct_Ratio'].values * 100.0
                self.ax.plot(xc, yc, color='#D95319', marker='o', linewidth=1.8, markersize=5.5, label='Charge Process (R_ct / R_pol %)')

            if len(df_discharge) > 0:
                yd = df_discharge['R_ct_Ratio'].values * 100.0
                self.ax.plot(xd, yd, color='#0072BD', marker='s', linewidth=1.8, markersize=5.5, label='Discharge Process (R_ct / R_pol %)')

            if len(df_charge) > 0 and len(df_discharge) > 0:
                self.ax.plot([xc[-1], xd[0]], [yc[-1], yd[0]], color='gray', linestyle=':', linewidth=1.2)

            self.ax.set_title("Charge Transfer Kinetic Dominance Cycle", fontweight='bold')
            self.ax.set_xlabel(x_label, fontweight='bold')
            self.ax.set_ylabel("R_ct / R_pol Contribution (%)", fontweight='bold')
            
            y_all = df['R_ct_Ratio'].values * 100.0
            y_max_val = max(float(y_all.max()), 10.0)
            self.ax.set_ylim(0, min(100.0, y_max_val * 1.25))
            self.ax.legend(loc='best')

        self._apply_scientific_grid()

    def _export_merged_data(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Batch In-Situ Evolution", "InSitu_Batch_Evolution.xlsx", "Excel Files (*.xlsx)"
        )
        if not file_path:
            return

        try:
            with pd.ExcelWriter(file_path) as writer:
                if self.merged_df is not None:
                    self.merged_df.to_excel(writer, sheet_name='Full_GCD_Profile', index=False)
                if self.drt_mapped_df is not None:
                    self.drt_mapped_df.to_excel(writer, sheet_name='Kinetic_Impedance_Evolution', index=False)

            self.log_ready.emit(f"✅ 包含 95% 置信区间与物理扩散的大表已导出: {os.path.basename(file_path)}")
            QMessageBox.information(self, "Success", f"全套原位阻抗-状态演变数据已保存至:\n{file_path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"导出失败: {e}")