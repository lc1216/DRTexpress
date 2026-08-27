import os
import numpy as np
from scipy.signal import savgol_filter
from scipy.integrate import cumulative_trapezoid

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
                             QFormLayout, QSpinBox, QDoubleSpinBox, QComboBox, 
                             QFileDialog, QMessageBox, QGroupBox, QCheckBox, 
                             QDialog, QLineEdit, QDialogButtonBox)
from PyQt6.QtCore import pyqtSignal

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class AdvancedParamsDialog(QDialog):
    """高级电化学参数设置弹窗"""
    def __init__(self, parent=None, current_params=None):
        super().__init__(parent)
        self.setWindowTitle("高级电化学指令参数设置")
        self.resize(360, 320)
        
        if current_params is None:
            current_params = {}
            
        layout = QVBoxLayout(self)
        form = QFormLayout()

        # 1. 保存文件夹路径
        self.folder_input = QLineEdit(current_params.get('folder', r"C:/Users/Default/Desktop"))
        form.addRow("输出目录 folder:", self.folder_input)

        # 2. EIS 振幅 amp
        self.amp_spin = QDoubleSpinBox()
        self.amp_spin.setRange(0.0001, 1.0)
        self.amp_spin.setDecimals(4)
        self.amp_spin.setSingleStep(0.001)
        self.amp_spin.setValue(current_params.get('amp', 0.005))
        form.addRow("EIS 扰动振幅 amp (V):", self.amp_spin)

        # 3. EIS 预静置时间 qt
        self.qt_spin = QSpinBox()
        self.qt_spin.setRange(0, 3600)
        self.qt_spin.setValue(current_params.get('qt', 2))
        form.addRow("EIS 预静置时间 qt (s):", self.qt_spin)

        # 4. 步骤切换延迟 delay
        self.delay_spin = QSpinBox()
        self.delay_spin.setRange(0, 3600)
        self.delay_spin.setValue(current_params.get('delay', 10))
        form.addRow("指令缓冲延迟 delay (s):", self.delay_spin)

        # 5. CP 最大充电时间 Tc
        self.tc_spin = QDoubleSpinBox()
        self.tc_spin.setRange(1, 1e7)
        self.tc_spin.setValue(current_params.get('Tc', 86400.0))
        form.addRow("充电超时上限 Tc (s):", self.tc_spin)

        # 6. CP 最大放电时间 Ta
        self.ta_spin = QDoubleSpinBox()
        self.ta_spin.setRange(1, 1e7)
        self.ta_spin.setValue(current_params.get('Ta', 86400.0))
        form.addRow("放电超时上限 Ta (s):", self.ta_spin)

        # 7. CP 采样时间间隔 si
        self.si_spin = QDoubleSpinBox()
        self.si_spin.setRange(0.001, 100.0)
        self.si_spin.setDecimals(3)
        self.si_spin.setValue(current_params.get('si', 0.1))
        form.addRow("CP 采样间隔 si (s):", self.si_spin)

        # 8. CP 循环圈数 cl
        self.cl_spin = QSpinBox()
        self.cl_spin.setRange(1, 1000)
        self.cl_spin.setValue(current_params.get('cl', 1))
        form.addRow("CP 循环圈数 cl:", self.cl_spin)

        layout.addLayout(form)

        # 确认与取消按钮
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_params(self) -> dict:
        return {
            'folder': self.folder_input.text().strip(),
            'amp': self.amp_spin.value(),
            'qt': self.qt_spin.value(),
            'delay': self.delay_spin.value(),
            'Tc': self.tc_spin.value(),
            'Ta': self.ta_spin.value(),
            'si': self.si_spin.value(),
            'cl': self.cl_spin.value(),
        }


class ModChiMacro(QWidget):
    log_ready = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gcd_x = None  # 时间/容量数据
        self.gcd_y = None  # 电压数据
        
        # 存储弹窗设置的高级参数默认值
        self.adv_params = {
            'folder': r"C:/Users/Default/Desktop",
            'amp': 0.005,
            'qt': 2,
            'delay': 10,
            'Tc': 86400.0,
            'Ta': 86400.0,
            'si': 0.1,
            'cl': 1
        }
        
        # 实例化右侧绘图面板
        self.plot_panel = QWidget()
        self._init_plot_panel()
        
        # 初始化左侧控制UI
        self._init_control_ui()

    def _init_control_ui(self):
        """初始化左侧控制面板 UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        # 文件加载组
        grp_file = QGroupBox("1. 数据源导入")
        file_layout = QVBoxLayout(grp_file)
        self.btn_load = QPushButton("📁 加载 GCD 充放电数据 (.txt / .csv)")
        self.btn_load.setStyleSheet("padding: 6px; font-weight: bold;")
        self.btn_load.clicked.connect(self._load_gcd_file)
        self.lbl_file_info = QLabel("未加载文件")
        self.lbl_file_info.setStyleSheet("color: #7F8C8D; font-size: 11px;")
        file_layout.addWidget(self.btn_load)
        file_layout.addWidget(self.lbl_file_info)
        layout.addWidget(grp_file)

        # 基础参数配置组（保持图片中的基础参数不变）
        grp_param = QGroupBox("2. 采样与电化学参数")
        form = QFormLayout(grp_param)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["1 - 智能弧长密度", "2 - 等电压对齐", "3 - 等容量间隔"])
        self.mode_combo.setCurrentIndex(1)
        form.addRow("采样模式:", self.mode_combo)

        self.pts_spin = QSpinBox()
        self.pts_spin.setRange(5, 201)
        self.pts_spin.setValue(51)
        self.pts_spin.setSingleStep(2)
        form.addRow("采样点数 (奇数):", self.pts_spin)

        self.ic_spin = QDoubleSpinBox()
        self.ic_spin.setRange(-10.0, 10.0)
        self.ic_spin.setValue(0.0)
        self.ic_spin.setDecimals(6)
        form.addRow("充电电流 Ic (A):", self.ic_spin)

        self.ia_spin = QDoubleSpinBox()
        self.ia_spin.setRange(-10.0, 10.0)
        self.ia_spin.setValue(0.0)
        self.ia_spin.setDecimals(6)
        form.addRow("放电电流 Ia (A):", self.ia_spin)

        self.eh_spin = QDoubleSpinBox()
        self.eh_spin.setRange(-10.0, 10.0)
        self.eh_spin.setValue(4.00)
        self.eh_spin.setDecimals(2)
        form.addRow("上限电压 Eh (V):", self.eh_spin)

        self.el_spin = QDoubleSpinBox()
        self.el_spin.setRange(-10.0, 10.0)
        self.el_spin.setValue(1.98)
        self.el_spin.setDecimals(2)
        form.addRow("下限电压 El (V):", self.el_spin)

        self.fh_spin = QDoubleSpinBox()
        self.fh_spin.setRange(1e-3, 1e7)
        self.fh_spin.setValue(100000.0)
        self.fh_spin.setDecimals(2)
        form.addRow("EIS 高频 fh (Hz):", self.fh_spin)

        self.fl_spin = QDoubleSpinBox()
        self.fl_spin.setRange(1e-4, 1e5)
        self.fl_spin.setValue(0.01)
        self.fl_spin.setDecimals(2)
        form.addRow("EIS 低频 fl (Hz):", self.fl_spin)

        self.chk_align = QCheckBox("首节点充放电对齐")
        self.chk_align.setChecked(True)
        form.addRow("", self.chk_align)

        # 额外控制控件：点击弹出高级参数设置窗口
        self.btn_adv_params = QPushButton("⚙️ 设置高级电化学指令参数...")
        self.btn_adv_params.setStyleSheet("padding: 5px; margin-top: 4px;")
        self.btn_adv_params.clicked.connect(self._open_adv_params_dialog)
        form.addRow(self.btn_adv_params)

        layout.addWidget(grp_param)

        # 预览与导出操作
        self.btn_preview = QPushButton("🔄 预览采样触发点")
        self.btn_preview.clicked.connect(self._update_preview)
        layout.addWidget(self.btn_preview)

        self.btn_export = QPushButton("⚡ 生成并导出 CHI 宏脚本 (.mcr / .txt)")
        self.btn_export.setStyleSheet("background-color: #27AE60; color: white; font-weight: bold; padding: 8px;")
        self.btn_export.clicked.connect(self._export_macro)
        layout.addWidget(self.btn_export)

        layout.addStretch()

    def _init_plot_panel(self):
        """初始化右侧画布视图"""
        plot_layout = QVBoxLayout(self.plot_panel)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("GCD Curve & Macro EIS Trigger Points")
        self.ax.set_xlabel("Capacity / Time")
        self.ax.set_ylabel("Voltage (V)")
        self.ax.grid(True, linestyle="--", alpha=0.6)
        
        plot_layout.addWidget(self.canvas)

    def _open_adv_params_dialog(self):
        """打开高级参数控制面板面板"""
        dlg = AdvancedParamsDialog(self, self.adv_params)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.adv_params = dlg.get_params()
            self.log_ready.emit("高级电化学指令参数已更新。")

    def _load_gcd_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择 GCD 数据文件", "", "Data Files (*.txt *.csv *.dat);;All Files (*)")
        if not file_path:
            return

        try:
            data = np.loadtxt(file_path, delimiter=None)
            if data.ndim == 1 or data.shape[1] < 2:
                data = np.loadtxt(file_path, delimiter=',')
                
            self.gcd_x = data[:, 0]
            self.gcd_y = data[:, 1]
            
            self.eh_spin.setValue(float(np.max(self.gcd_y)))
            self.el_spin.setValue(float(np.min(self.gcd_y)))
            
            filename = os.path.basename(file_path)
            self.lbl_file_info.setText(f"已加载: {filename} ({len(self.gcd_x)} pts)")
            self.log_ready.emit(f"成功导入 GCD 文件: {filename}")
            
            self._update_preview()
        except Exception as e:
            QMessageBox.critical(self, "数据加载失败", f"无法解析数据文件:\n{str(e)}")
            self.log_ready.emit(f"加载数据失败: {str(e)}")

    def _update_preview(self):
        """更新右侧画布显示 GCD 与采样点"""
        if self.gcd_x is None or self.gcd_y is None:
            return

        params = self._get_params_dict()
        self.ax.clear()
        
        diff_X = np.diff(self.gcd_x)
        jump_candidates = np.where(diff_X < -np.max(self.gcd_x) * 0.2)[0]
        
        if len(jump_candidates) > 0:
            x_jump = jump_candidates[0]
            idx1, idx2 = np.arange(0, x_jump + 1), np.arange(x_jump + 1, len(self.gcd_x))
        else:
            mIdx, mnIdx = np.argmax(self.gcd_y), np.argmin(self.gcd_y)
            idx_5 = max(2, int(round(len(self.gcd_y) * 0.05)))
            jump_idx = mIdx if (np.mean(self.gcd_y[:idx_5]) < np.mean(self.gcd_y[-idx_5:]) or self.gcd_y[idx_5] > self.gcd_y[0]) else mnIdx
            idx1, idx2 = np.arange(0, jump_idx + 1), np.arange(jump_idx, len(self.gcd_x))

        self.ax.plot(self.gcd_x[idx1], self.gcd_y[idx1], 'b-', label="Original GCD", alpha=0.7)
        self.ax.plot(self.gcd_x[idx2], self.gcd_y[idx2], 'b-', alpha=0.7)

        x1, y1, x2, y2 = self._calculate_sampling_points(params)
        if len(x1) > 0:
            self.ax.scatter(x1, y1, color='red', s=30, zorder=5, label="Charge EIS Points")
        if len(x2) > 0:
            self.ax.scatter(x2, y2, color='green', s=30, zorder=5, label="Discharge EIS Points")

        self.ax.set_title("GCD Curve & Macro EIS Trigger Points")
        self.ax.set_xlabel("Capacity / Time")
        self.ax.set_ylabel("Voltage (V)")
        self.ax.grid(True, linestyle="--", alpha=0.5)
        self.ax.legend(loc="best")
        self.canvas.draw()
        
        self.log_ready.emit(f"预览已更新: 充电 {len(x1)} 点, 放电 {len(x2)} 点 (区间 [{params['El']}V, {params['Eh']}V])")

    def _export_macro(self):
        if self.gcd_x is None or self.gcd_y is None:
            QMessageBox.warning(self, "导出提示", "请先加载 GCD 数据文件！")
            return

        file_filter = "Macro Files (*.mcr);;Text Files (*.txt);;All Files (*)"
        save_path, selected_filter = QFileDialog.getSaveFileName(
            self, 
            "保存 CHI 宏脚本", 
            "chi_macro.mcr", 
            file_filter
        )
        
        if not save_path:
            return

        ext = os.path.splitext(save_path)[1].lower()
        if not ext:
            if "Text Files" in selected_filter:
                save_path += ".txt"
            else:
                save_path += ".mcr"

        try:
            params = self._get_params_dict()
            self.generate_macro(self.gcd_x, self.gcd_y, save_path, params)
            QMessageBox.information(self, "导出成功", f"CHI 宏脚本已成功保存至:\n{save_path}")
            self.log_ready.emit(f"宏脚本成功输出至: {save_path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"写入宏文件时出错:\n{str(e)}")
            self.log_ready.emit(f"导出宏文件异常: {str(e)}")

    def _get_params_dict(self) -> dict:
        """合并界面基础参数与弹窗的高级参数"""
        base_params = {
            'mode': self.mode_combo.currentIndex() + 1,
            'n_points': self.pts_spin.value(),
            'Ic': self.ic_spin.value(),
            'Ia': self.ia_spin.value(),
            'Eh': self.eh_spin.value(),
            'El': self.el_spin.value(),
            'fh': self.fh_spin.value(),
            'fl': self.fl_spin.value(),
            'align_start': self.chk_align.isChecked()
        }
        # 合并高级配置项
        base_params.update(self.adv_params)
        return base_params

    @staticmethod
    def num2plain(x: float) -> str:
        s = f"{x:.10f}".rstrip('0').rstrip('.')
        if '.' not in s:
            s = f"{round(x)}"
        return s

    @staticmethod
    def find_crossings(vals: np.ndarray, S_arr: np.ndarray, targets: np.ndarray, is_inc: bool) -> np.ndarray:
        s_res = np.zeros(len(targets))
        for k, target in enumerate(targets):
            idx = np.where(vals >= target)[0] if is_inc else np.where(vals <= target)[0]
            if len(idx) == 0:
                s_res[k] = S_arr[-1]
            elif idx[0] == 0:
                s_res[k] = S_arr[0]
            else:
                i = idx[0]
                denom = (vals[i] - vals[i-1]) + 1e-12
                w = (target - vals[i-1]) / denom
                s_res[k] = S_arr[i-1] + w * (S_arr[i] - S_arr[i-1])
        return s_res

    def _calculate_sampling_points(self, params: dict):
        N_total = int(params.get('n_points', 51))
        if N_total % 2 == 0:
            N_total += 1
            
        mode_idx = params.get('mode', 2)
        diff_X = np.diff(self.gcd_x)
        jump_candidates = np.where(diff_X < -np.max(self.gcd_x) * 0.2)[0]
        
        if len(jump_candidates) > 0:
            x_jump = jump_candidates[0]
            idx1, idx2 = np.arange(0, x_jump + 1), np.arange(x_jump + 1, len(self.gcd_x))
        else:
            mIdx, mnIdx = np.argmax(self.gcd_y), np.argmin(self.gcd_y)
            idx_5 = max(2, int(round(len(self.gcd_y) * 0.05)))
            jump_idx = mIdx if (np.mean(self.gcd_y[:idx_5]) < np.mean(self.gcd_y[-idx_5:]) or self.gcd_y[idx_5] > self.gcd_y[0]) else mnIdx
            idx1, idx2 = np.arange(0, jump_idx + 1), np.arange(jump_idx, len(self.gcd_x))
            
        N_charge = (N_total // 2) + 1
        N_discharge_full = N_total - N_charge + 1
        
        input_v_lims = (params['El'], params['Eh'])
        
        x1, y1, _ = self.extract_target_points(self.gcd_x[idx1], self.gcd_y[idx1], N_charge, mode_idx, input_v_lims)
        x2_full, y2_full, _ = self.extract_target_points(self.gcd_x[idx2], self.gcd_y[idx2], N_discharge_full, mode_idx, input_v_lims)
        
        x2 = x2_full[1:] if len(x2_full) > 1 else x2_full
        y2 = y2_full[1:] if len(y2_full) > 1 else y2_full
        
        return x1, y1, x2, y2

    @classmethod
    def extract_target_points(cls, X: np.ndarray, Y: np.ndarray, n_pts: int, mode: int, v_lims: tuple) -> tuple:
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        if len(X) < 5:
            return np.array([]), np.array([]), True

        is_charge = Y[-1] > Y[0]
        X_norm = (X - np.min(X)) / (np.max(X) - np.min(X) + 1e-6)
        Y_norm = (Y - np.min(Y)) / (np.max(Y) - np.min(Y) + 1e-6)
        
        dX = np.insert(np.diff(X_norm), 0, 0.0)
        dY = np.insert(np.diff(Y_norm), 0, 0.0)
        S = np.cumsum(np.sqrt(dX**2 + dY**2))
        
        valid = np.insert(np.diff(S), 0, 1.0) > 1e-6
        S, X, Y = S[valid], X[valid], Y[valid]
        
        win_len = min(15, len(Y) if len(Y) % 2 != 0 else len(Y) - 1)
        if win_len >= 3:
            Y_sm, X_sm = savgol_filter(Y, win_len, 2), savgol_filter(X, win_len, 2)
        else:
            Y_sm, X_sm = Y, X
            
        if mode == 1:
            dY_dS = np.gradient(Y_sm, S)
            weight = 1.0 / (np.abs(dY_dS) + np.max(np.abs(dY_dS)) * 0.05 + 1e-6)
            C = cumulative_trapezoid(weight, S, initial=0)
            C_norm = C / C[-1]
            uC, uid = np.unique(C_norm, return_index=True)
            s_pts = np.clip(np.interp(np.linspace(0, 1, n_pts), uC, S[uid]), S[0], S[-1])
            y_pts = np.interp(s_pts, S, Y)
        elif mode == 2:
            t_Y = np.linspace(v_lims[0], v_lims[1], n_pts) if is_charge else np.linspace(v_lims[1], v_lims[0], n_pts)
            s_pts = np.clip(cls.find_crossings(Y_sm, S, t_Y, is_charge), S[0], S[-1])
            y_pts = t_Y
        else:
            is_inc = X_sm[-1] > X_sm[0]
            t_X = np.linspace(np.min(X_sm), np.max(X_sm), n_pts) if is_inc else np.linspace(np.max(X_sm), np.min(X_sm), n_pts)
            s_pts = np.clip(cls.find_crossings(X_sm, S, t_X, is_inc), S[0], S[-1])
            y_pts = np.interp(s_pts, S, Y)
            
        return np.interp(s_pts, S, X), y_pts, is_charge

    @classmethod
    def write_voltage_macro(cls, fid, seg_data: dict, params: dict, eis_idx: int, cp_idx: int, is_first: bool) -> tuple:
        if len(seg_data['y']) == 0:
            return eis_idx, cp_idx
        
        V_lst, is_ch = seg_data['y'], seg_data['is_charge']
        
        # 从 params 读入全部动态控制项
        Ia, Ic = params['Ia'], params['Ic']
        Tc, Ta = params['Tc'], params['Ta']
        Eh, El = params['Eh'], params['El']
        fl, fh = params['fl'], params['fh']
        amp, qt = params['amp'], params['qt']
        delay = params['delay']
        si, cl = params['si'], params['cl']
        align_start = params.get('align_start', False)
        
        if is_first:
            fid.write(f"# EIS-OCV\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-OCV\ntsave=EIS-OCV\ndelay: {cls.num2plain(delay)}\n\n")
            
            if align_start:
                # =========================================================================
                # 【GCD 对齐参数说明与配置规则】
                # CHI 要求 eh 严格大于 el (eh > el)。参数必须根据开路电压 (OCV) 与目标电位的关系动态设定：
                # 1. 充电对齐 (OCV < Target, pn: p):
                #    - pn 设为 'p' (充电极性)
                #    - eh 设为目标对齐电压 (V_lst[0])，到达该电压时自动截止停机
                #    - el 设为安全下限保护值 (El)，必须严格小于初始 OCV (例如 1.5 V 或 1.0 V)
                # 2. 放电对齐 (OCV > Target, pn: n):
                #    - pn 设为 'n' (放电极性)
                #    - eh 设为安全上限保护值 (Eh)，必须严格大于初始 OCV (例如 2.5 V 或 4.0 V)
                #    - el 设为目标对齐电压 (V_lst[0])，降至该电压时自动截止停机
                # =========================================================================
                align_mode_str = "充电对齐 (OCV < Target)" if is_ch else "放电对齐 (OCV > Target)"
                fid.write(f"# === GCD Alignment: {align_mode_str} ===\n")
                fid.write(f"# Rules: if OCV < Target -> pn: p, eh: Target({V_lst[0]:.3f}V), el: Safety Low Limit({El}V)\n")
                fid.write(f"#        if OCV > Target -> pn: n, eh: Safety High Limit({Eh}V), el: Target({V_lst[0]:.3f}V)\n")
                fid.write(f"# Align to: {V_lst[0]:.3f} V\ntech: cp\nic: {cls.num2plain(Ic)}\nia: {cls.num2plain(Ia)}\n")
                fid.write(f"eh: {cls.num2plain(Eh if not is_ch else V_lst[0])}\nel: {cls.num2plain(V_lst[0] if is_ch else El)}\ntc: {cls.num2plain(Tc)}\nta: {cls.num2plain(Ta)}\npn: {'p' if is_ch else 'n'}\n")
                fid.write(f"si: {cls.num2plain(si)}\ncl: {cls.num2plain(cl)}\nrun\nsave=GCD-Align\ntsave=GCD-Align\ndelay: {cls.num2plain(delay)}\n\n")
                
                pn_s = 'p' if is_ch else 'n'
                fid.write(f"# EIS-{eis_idx}\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-{pn_s}-{eis_idx}\ntsave=EIS-{pn_s}-{eis_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                eis_idx += 1

            for k in range(1, len(V_lst)):
                nV = max(El, min(Eh, V_lst[k]))
                fid.write(f"# CP-{cp_idx}\ntech: cp\nic: {cls.num2plain(Ic)}\nia: {cls.num2plain(Ia)}\n")
                fid.write(f"eh: {cls.num2plain(nV if is_ch else Eh)}\nel: {cls.num2plain(El if is_ch else nV)}\ntc: {cls.num2plain(Tc)}\nta: {cls.num2plain(Ta)}\npn: {'p' if is_ch else 'n'}\n")
                fid.write(f"si: {cls.num2plain(si)}\ncl: {cls.num2plain(cl)}\nrun\nsave=GCD-{'p' if is_ch else 'n'}-{cp_idx}\ntsave=GCD-{'p' if is_ch else 'n'}-{cp_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                cp_idx += 1
                
                pn_s = 'p' if is_ch else 'n'
                fid.write(f"# EIS-{eis_idx}\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-{pn_s}-{eis_idx}\ntsave=EIS-{pn_s}-{eis_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                eis_idx += 1
        else:
            for k in range(len(V_lst)):
                nV = max(El, min(Eh, V_lst[k]))
                fid.write(f"# CP-{cp_idx}\ntech: cp\nic: {cls.num2plain(Ic)}\nia: {cls.num2plain(Ia)}\n")
                fid.write(f"eh: {cls.num2plain(nV if is_ch else Eh)}\nel: {cls.num2plain(El if is_ch else nV)}\ntc: {cls.num2plain(Tc)}\nta: {cls.num2plain(Ta)}\npn: {'p' if is_ch else 'n'}\n")
                fid.write(f"si: {cls.num2plain(si)}\ncl: {cls.num2plain(cl)}\nrun\nsave=GCD-{'p' if is_ch else 'n'}-{cp_idx}\ntsave=GCD-{'p' if is_ch else 'n'}-{cp_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                cp_idx += 1
                
                pn_s = 'p' if is_ch else 'n'
                fid.write(f"# EIS-{eis_idx}\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-{pn_s}-{eis_idx}\ntsave=EIS-{pn_s}-{eis_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                eis_idx += 1
                
        return eis_idx, cp_idx

    @classmethod
    def generate_macro(cls, gcd_x: np.ndarray, gcd_y: np.ndarray, save_path: str, params: dict):
        N_total = int(params.get('n_points', 51))
        if N_total % 2 == 0:
            N_total += 1
            
        mode_idx = params.get('mode', 2)
        diff_X = np.diff(gcd_x)
        jump_candidates = np.where(diff_X < -np.max(gcd_x) * 0.2)[0]
        
        if len(jump_candidates) > 0:
            x_jump = jump_candidates[0]
            idx1, idx2 = np.arange(0, x_jump + 1), np.arange(x_jump + 1, len(gcd_x))
        else:
            mIdx, mnIdx = np.argmax(gcd_y), np.argmin(gcd_y)
            idx_5 = max(2, int(round(len(gcd_y) * 0.05)))
            jump_idx = mIdx if (np.mean(gcd_y[:idx_5]) < np.mean(gcd_y[-idx_5:]) or gcd_y[idx_5] > gcd_y[0]) else mnIdx
            idx1, idx2 = np.arange(0, jump_idx + 1), np.arange(jump_idx, len(gcd_x))
            
        N_charge = (N_total // 2) + 1
        N_discharge_full = N_total - N_charge + 1
        
        input_v_lims = (params['El'], params['Eh'])
        
        x1, y1, c1 = cls.extract_target_points(gcd_x[idx1], gcd_y[idx1], N_charge, mode_idx, input_v_lims)
        x2_f, y2_f, c2 = cls.extract_target_points(gcd_x[idx2], gcd_y[idx2], N_discharge_full, mode_idx, input_v_lims)
        
        x2 = x2_f[1:] if len(x2_f) > 1 else x2_f
        y2 = y2_f[1:] if len(y2_f) > 1 else y2_f
        
        save_dir = os.path.dirname(os.path.abspath(save_path))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            
        folder_path = params.get('folder', r"C:/Users/Default/Desktop")
            
        with open(save_path, 'w', encoding='utf-8') as fid:
            fid.write(f"folder={folder_path}\n\n")
            e_idx, c_idx = cls.write_voltage_macro(
                fid, {'x': x1, 'y': y1, 'is_charge': c1}, params, 1, 1, True
            )
            cls.write_voltage_macro(
                fid, {'x': x2, 'y': y2, 'is_charge': c2}, params, e_idx, c_idx, False
            )
            fid.write("end\n")


generate_chi_macro_from_gcd = ModChiMacro.generate_macro