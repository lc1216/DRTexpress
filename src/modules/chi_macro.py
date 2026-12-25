import os
import numpy as np
from scipy.signal import savgol_filter
from scipy.integrate import cumulative_trapezoid

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton, 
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


def describe_write_error(path: str, exc: BaseException) -> str:
    """把写入失败翻译成"用户能照着做"的提示。"""
    if isinstance(exc, PermissionError):
        return (
            f"无法写入：\n{path}\n\n"
            "常见原因（按可能性排序）：\n"
            "• 该文件正被别的程序打开 —— MobaXterm / 记事本 / Excel 等，关闭后重试\n"
            "• 文件或所在文件夹是只读的\n"
            "• 杀毒软件/同步盘拦截了写入\n\n"
            "可以点“是”换一个文件名或目录另存。"
        )
    return f"写入宏文件时出错：\n{exc}"


def step_limits(target_voltage, is_charge, upper_limit, lower_limit):
    """一个 CP 步的 (eh, el)。CHI 要求 eh 严格大于 el，否则指令无效。"""
    if is_charge:
        return target_voltage, lower_limit
    return upper_limit, target_voltage


def is_boundary_target(target_voltage, is_charge, upper_limit, lower_limit,
                       eps=1e-6) -> bool:
    """目标电压是否落在充/放方向的**边界**上（此时无需 CP 对齐，直接测 EIS）。"""
    target = float(target_voltage)
    if is_charge:
        return target <= float(lower_limit) + eps
    return target >= float(upper_limit) - eps


def step_is_valid(target_voltage, is_charge, upper_limit, lower_limit, margin=1e-9) -> bool:
    eh, el = step_limits(target_voltage, is_charge, upper_limit, lower_limit)
    return eh > el + margin


def _split_segments(gcd_x, gcd_y):
    """按容量/时间跳变或电压极值把 GCD 数据切成两段（充、放）。

    这是唯一的一处分段实现：绘制预览、目标点计算与校验都复用它，
    避免同一段逻辑散落三份、各自漂移。点数过少时安全退化（不越界）。
    """
    gcd_x = np.asarray(gcd_x, dtype=float)
    gcd_y = np.asarray(gcd_y, dtype=float)
    if gcd_x.size < 3:
        return [(gcd_x, gcd_y), (np.array([]), np.array([]))]

    diff_x = np.diff(gcd_x)
    jump_candidates = np.where(diff_x < -np.max(gcd_x) * 0.2)[0]
    if len(jump_candidates) > 0:
        x_jump = jump_candidates[0]
        index_sets = (np.arange(0, x_jump + 1), np.arange(x_jump + 1, len(gcd_x)))
    else:
        max_index, min_index = np.argmax(gcd_y), np.argmin(gcd_y)
        window = int(min(max(2, round(len(gcd_y) * 0.05)), len(gcd_y) - 1))
        jump_index = max_index if (
            np.mean(gcd_y[:window]) < np.mean(gcd_y[-window:]) or gcd_y[window] > gcd_y[0]
        ) else min_index
        index_sets = (np.arange(0, jump_index + 1), np.arange(jump_index, len(gcd_x)))
    return [(gcd_x[index], gcd_y[index]) for index in index_sets]


# 目标电压与实测窗口的**弛豫容差**：50 mV。
#
# 为什么需要它：GCD 的充/放电段在转入 EIS 之前，电位会因弛豫/内阻回落几个到几十 mV，
# 所以实测端点几乎不可能精确等于预设的 Eh/El（真实数据里常见 10~20 mV 的差距）。
# 这不是数据质量问题，因此不该判为"不可达"。
# 注意：**目标电压仍严格使用预设的 Eh/El**，不会吸附到实测值；
# 这个容差只影响"要不要拦下这次导出"的判断。
_UNREACHABLE_TOLERANCE_V = 0.05


def _measured_voltage_window(gcd_y) -> tuple:
    """实测电位窗口 (min, max)，忽略 NaN/inf；空数据返回 (0, 0)。"""
    values = np.asarray(gcd_y, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 0.0
    return float(np.min(values)), float(np.max(values))


def _endpoint_deviation(params, gcd_y) -> tuple:
    """预设 Eh/El 与实测窗口两端的偏差（正数 = 实测范围比预设窄多少伏）。

    返回 `(dev_low, dev_high)`；用于在导出日志里提示"落在弛豫容差内"，
    而不是把它当错误。
    """
    low, high = _measured_voltage_window(gcd_y)
    preset_low = float(params.get('El', 0.0) or 0.0)
    preset_high = float(params.get('Eh', 0.0) or 0.0)
    return max(0.0, low - preset_low), max(0.0, preset_high - high)


def _unreachable_targets(params, gcd_x, gcd_y) -> list:
    """等电压采样模式下，实测数据覆盖不到的目标电压。

    只有 mode 2（等电压对齐）会下达"绝对电压"目标；另两种模式的目标由数据插值得到，
    天然落在范围内，因此无需校验。

    **判定基准是整段 GCD 的电位窗口，而不是充/放各自的范围**：
    目标是"仪器要把电位按住"的绝对值，它与这个电压曾在充电半段还是放电半段出现无关。
    之前按分段判定，会出现"充电段最低 2.019 V、放电段最高 3.989 V，于是 2.000/4.000
    被判不可达"的情况 —— 而实测数据其实完整覆盖了 2.000~4.000 V。
    """
    if int(params.get('mode', 2) or 2) != 2:
        return []

    total = int(params.get('n_points', 51) or 51)
    if total % 2 == 0:
        total += 1
    n_charge = (total // 2) + 1
    n_discharge = total - n_charge + 1
    lower, upper = float(params.get('El', 0.0) or 0.0), float(params.get('Eh', 0.0) or 0.0)

    low, high = _measured_voltage_window(gcd_y)
    targets = np.concatenate([
        np.linspace(lower, upper, n_charge),
        np.linspace(upper, lower, n_discharge),
    ])
    tolerance = _UNREACHABLE_TOLERANCE_V
    unreachable = [round(float(value), 4) for value in targets
                   if value < low - tolerance or value > high + tolerance]
    return sorted(set(unreachable))


def _target_voltages(params, gcd_x, gcd_y) -> list:
    """各采样模式的实际目标电压（充/放两段）。

    与 `ModChiMacro._calculate_sampling_points` 保持同一分段/点数规则；
    放电段首点与充电段末点共享，这里同样去掉重复的首点。
    """
    mode = int(params.get('mode', 2) or 2)
    total = int(params.get('n_points', 51) or 51)
    if total % 2 == 0:
        total += 1
    n_charge = (total // 2) + 1
    n_discharge = total - n_charge + 1
    lower = float(params.get('El', 0.0) or 0.0)
    upper = float(params.get('Eh', 0.0) or 0.0)
    if mode == 2:
        return [np.linspace(lower, upper, n_charge).tolist(),
                np.linspace(upper, lower, n_discharge).tolist()]

    (seg1_x, seg1_y), (seg2_x, seg2_y) = _split_segments(gcd_x, gcd_y)
    _x1, y1, _ = ModChiMacro.extract_target_points(
        seg1_x, seg1_y, n_charge, mode, (lower, upper))
    _x2, y2, _ = ModChiMacro.extract_target_points(
        seg2_x, seg2_y, n_discharge, mode, (lower, upper))
    return [np.asarray(y1, dtype=float).tolist(),
            np.asarray(y2, dtype=float)[1:].tolist()]


def _out_of_range_targets(params, gcd_x, gcd_y) -> list:
    """模式 1/3 的目标由数据插值得到，可能超出预设 [El, Eh]。

    写出阶段会用 `max(El, min(Eh, V))` 夹紧 —— 若目标已越界，夹紧会产生
    大量重复端点电压的步骤，校验必须提前拦下而不是静默生成。
    """
    if int(params.get('mode', 2) or 2) == 2:
        return []
    lower = float(params.get('El', 0.0) or 0.0)
    upper = float(params.get('Eh', 0.0) or 0.0)
    eps = 1e-6
    values = []
    for segment in _target_voltages(params, gcd_x, gcd_y):
        values.extend(round(float(v), 4) for v in segment
                      if not (lower - eps <= float(v) <= upper + eps))
    return sorted(set(values))


class ModChiMacro(QWidget):
    log_ready = pyqtSignal(str)

    def validate_plan(self, params: dict, gcd_x, gcd_y) -> list:
        """导出前的完整校验；返回问题清单（空列表 = 可以导出）。

        CHI 对指令有硬性要求（`eh > el`、电流必须为正等），而"目标电压是否可达"取决于
        实测 GCD 的电位范围。与其生成一个会被仪器拒绝、或把几十个点挤在同一电压上的宏，
        不如在导出前把问题讲清楚。
        """
        problems = []

        def require(condition, message):
            if not condition:
                problems.append(message)

        require(float(params.get('Ic', 0) or 0) > 0, "充电电流 Ic 必须为正数（0 会生成无效的 ic 指令）")
        require(float(params.get('Ia', 0) or 0) > 0, "放电电流 Ia 必须为正数（0 会生成无效的 ia 指令）")
        require(float(params.get('Eh', 0) or 0) > float(params.get('El', 0) or 0),
                "上限电压 Eh 必须严格大于下限电压 El（CHI 要求 eh > el）")
        require(float(params.get('fh', 0) or 0) > float(params.get('fl', 0) or 0),
                "EIS 高频 fh 必须大于低频 fl")
        require(float(params.get('amp', 0) or 0) > 0, "EIS 扰动幅值 amp 必须为正数")
        require(float(params.get('si', 0) or 0) > 0, "采样间隔 si 必须为正数")
        require(int(params.get('cl', 0) or 0) >= 1, "循环圈数 cl 必须 >= 1")
        require(float(params.get('Tc', 0) or 0) > 0, "充电超时 Tc 必须为正数")
        require(float(params.get('Ta', 0) or 0) > 0, "放电超时 Ta 必须为正数")
        require(bool(str(params.get('folder', '') or '').strip()),
                "输出目录 folder 不能为空（否则仪器会把文件写到意外位置）")

        unreachable = _unreachable_targets(params, gcd_x, gcd_y)
        if unreachable:
            shown = ", ".join(f"{value:.3f} V" for value in unreachable[:6])
            more = " ..." if len(unreachable) > 6 else ""
            low, high = _measured_voltage_window(gcd_y)
            problems.append(
                f"以下目标电压在实测 GCD 数据中不可达: {shown}{more}；"
                f"实测电位范围 {low:.3f} ~ {high:.3f} V"
                f"（已按 {_UNREACHABLE_TOLERANCE_V * 1000:.0f} mV 弛豫容差放宽），"
                f"请把 Eh / El 收进该范围（当前 Eh={float(params.get('Eh', 0) or 0):.3f}、"
                f"El={float(params.get('El', 0) or 0):.3f} V）"
            )
        out_of_range = _out_of_range_targets(params, gcd_x, gcd_y)
        if out_of_range:
            shown = ", ".join(f"{value:.3f} V" for value in out_of_range[:6])
            more = " ..." if len(out_of_range) > 6 else ""
            problems.append(
                f"采样目标电压超出预设 [El, Eh] 范围: {shown}{more}；"
                f"写出时会被夹到端点（多个测点重复同一电压）。"
                f"请放宽上下限，或调整采样点数/模式（当前模式 {params.get('mode', 2)}）。"
            )
        return problems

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
            # 统一读取层：支持带表头 / 逗号 / 分号 / UTF-8 / GBK 的 .txt / .csv。
            # 早先用 np.loadtxt（只有首个调用报错时才试逗号分隔，而带表头的 CSV 第一次就抛异常，
            # 回退分支根本到不了），界面写着支持 .csv 却完全读不了。
            from core.io import read_gcd

            gcd = read_gcd(file_path)
            x = np.asarray(gcd.time, dtype=float)
            y = np.asarray(gcd.voltage, dtype=float)
            if x.size < 3:
                raise ValueError(f"仅有 {x.size} 行有效数据，不足以确定充/放电分段")
            self.gcd_x = x
            self.gcd_y = y
            for note in gcd.notes:
                self.log_ready.emit(f"ℹ️ {note}")
            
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

        segments = _split_segments(self.gcd_x, self.gcd_y)
        (seg1_x, seg1_y), (seg2_x, seg2_y) = segments[0], segments[1]

        self.ax.plot(seg1_x, seg1_y, 'b-', label="Original GCD", alpha=0.7)
        self.ax.plot(seg2_x, seg2_y, 'b-', alpha=0.7)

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
            problems = self.validate_plan(params, self.gcd_x, self.gcd_y)
            if problems:
                detail = "宏脚本未生成，存在以下问题：\n\n• " + "\n• ".join(problems)
                self.log_ready.emit("❌ " + detail.replace("\n", " "))
                QMessageBox.critical(self, "Invalid Macro Plan", detail)
                return
            dev_low, dev_high = _endpoint_deviation(params, self.gcd_y)
            if dev_low > 0 or dev_high > 0:
                self.log_ready.emit(
                    f"ℹ️ 预设 Eh/El 与实测端点相差 {dev_low * 1000:.0f} / "
                    f"{dev_high * 1000:.0f} mV（弛豫），"
                    f"在 {_UNREACHABLE_TOLERANCE_V * 1000:.0f} mV 容差内，"
                    f"仍按预设电压生成")
            self.generate_macro(self.gcd_x, self.gcd_y, save_path, params)
            QMessageBox.information(self, "导出成功", f"CHI 宏脚本已成功保存至:\n{save_path}")
            self.log_ready.emit(f"宏脚本成功输出至: {save_path}")
        except PermissionError as exc:
            # 文件被占用 / 只读：给出可操作提示，并允许换路径重试
            self.log_ready.emit(f"❌ 无法写入 {save_path}（文件被占用或只读）")
            self._retry_export_elsewhere(save_path, exc)
        except Exception as e:
            QMessageBox.critical(self, "导出失败", describe_write_error(save_path, e))
            self.log_ready.emit(f"导出宏文件异常: {str(e)}")

    def _retry_export_elsewhere(self, failed_path: str, exc: BaseException) -> bool:
        """询问用户是否另存；成功返回 True。

        抽成独立方法是为了可测试：测试里替换掉两个对话框即可。
        """
        answer = QMessageBox.question(
            self, "文件被占用",
            describe_write_error(failed_path, exc),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes:
            return False

        try:
            params = self._get_params_dict()
        except Exception:            # noqa: BLE001 - 取值失败就没法重试了
            return False

        alt_path, _ = QFileDialog.getSaveFileName(
            self, "另存 CHI 宏脚本",
            os.path.basename(failed_path) or "chi_macro.mcr",
            "Macro Files (*.mcr);;Text Files (*.txt);;All Files (*)")
        if not alt_path:
            return False

        try:
            self.generate_macro(self.gcd_x, self.gcd_y, alt_path, params)
        except Exception as second:      # noqa: BLE001 - 直接把原因报给用户
            QMessageBox.critical(self, "导出失败", describe_write_error(alt_path, second))
            self.log_ready.emit(f"导出宏文件异常: {second}")
            return False

        QMessageBox.information(self, "导出成功", f"CHI 宏脚本已成功保存至:\n{alt_path}")
        self.log_ready.emit(f"宏脚本成功输出至: {alt_path}")
        return True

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
        (seg1_x, seg1_y), (seg2_x, seg2_y) = _split_segments(self.gcd_x, self.gcd_y)

        N_charge = (N_total // 2) + 1
        N_discharge_full = N_total - N_charge + 1

        input_v_lims = (params['El'], params['Eh'])

        x1, y1, _ = self.extract_target_points(seg1_x, seg1_y, N_charge, mode_idx, input_v_lims)
        x2_full, y2_full, _ = self.extract_target_points(seg2_x, seg2_y, N_discharge_full, mode_idx, input_v_lims)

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
            # 目标电压取**含端点**的等间隔网格：El、El+步长、…、Eh。
            # 例如 El=2、Eh=4、每侧 11 个点 → 2.0, 2.2, 2.4, …, 4.0（步长 0.2）。
            #
            # 早先取开区间（n_pts+2 再 [1:-1]）是为了躲开"目标 == El 时 eh == el"的无效指令，
            # 但那样网格既不含端点、步长也不是整数刻度，与用户预期不符。
            # 端点合法性改由生成器处理：边界电位无需 CP 对齐，直接做 EIS。
            limits = np.linspace(v_lims[0], v_lims[1], n_pts)
            t_Y = limits if is_charge else limits[::-1]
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
        skipped = []

        if is_first:
            fid.write(f"# EIS-OCV\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-OCV\ntsave=EIS-OCV\ndelay: {cls.num2plain(delay)}\n\n")

            if align_start:
                # =========================================================================
                # 【GCD 对齐参数说明与配置规则】
                # CHI 要求 eh 严格大于 el (eh > el)，否则该指令无效。参数按 OCV 与目标电位的关系设定：
                # 1. 充电对齐 (OCV < Target, pn: p):
                #    - pn 设为 'p' (充电极性)
                #    - eh 设为目标对齐电压 (V_lst[0])，到达该电压时自动截止停机
                #    - el 设为安全下限保护值 (El)，必须严格小于目标电压
                # 2. 放电对齐 (OCV > Target, pn: n):
                #    - pn 设为 'n' (放电极性)
                #    - eh 设为安全上限保护值 (Eh)，必须严格大于目标电压
                #    - el 设为目标对齐电压 (V_lst[0])，降至该电压时自动截止停机
                # 目标电压由 extract_target_points 取开区间内点，因此不会与 El/Eh 重合。
                # =========================================================================
                if step_is_valid(V_lst[0], is_ch, Eh, El):
                    align_eh, align_el = step_limits(float(V_lst[0]), is_ch, Eh, El)
                    align_mode_str = "充电对齐 (OCV < Target)" if is_ch else "放电对齐 (OCV > Target)"
                    fid.write(f"# === GCD Alignment: {align_mode_str} ===\n")
                    fid.write(f"# Rules: if OCV < Target -> pn: p, eh: Target({V_lst[0]:.3f}V), el: Safety Low Limit({El}V)\n")
                    fid.write(f"#        if OCV > Target -> pn: n, eh: Safety High Limit({Eh}V), el: Target({V_lst[0]:.3f}V)\n")
                    fid.write(f"# Align to: {V_lst[0]:.3f} V\ntech: cp\nic: {cls.num2plain(Ic)}\nia: {cls.num2plain(Ia)}\n")
                    # 充电：eh = 目标、el = 安全下限；放电：eh = 安全上限、el = 目标。
                    # 原实现写成 el = (V_lst[0] if is_ch else El)：充电时 eh == el（无效指令），
                    # 放电时又永远停不到目标电压。
                    fid.write(f"eh: {cls.num2plain(align_eh)}\nel: {cls.num2plain(align_el)}\ntc: {cls.num2plain(Tc)}\nta: {cls.num2plain(Ta)}\npn: {'p' if is_ch else 'n'}\n")
                    fid.write(f"si: {cls.num2plain(si)}\ncl: {cls.num2plain(cl)}\nrun\nsave=GCD-Align\ntsave=GCD-Align\ndelay: {cls.num2plain(delay)}\n\n")

                    pn_s = 'p' if is_ch else 'n'
                    fid.write(f"# EIS-{eis_idx}\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-{pn_s}-{eis_idx}\ntsave=EIS-{pn_s}-{eis_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                    eis_idx += 1
                elif is_boundary_target(V_lst[0], is_ch, Eh, El):
                    # 首点正好是边界（默认"等电压"模式下必然如此）：从任意 OCV 对齐到边界
                    # 需要**反向**一步 —— 充电方向目标 = El（放下去），放电方向目标 = Eh（充上去），
                    # 两者都有 eh(=Eh) > el(=El)，是合法 CP。
                    # 早先这里直接跳过对齐只写 EIS，导致"首节点充放电对齐"在默认模式下从未生效，
                    # 第一张 EIS 实际是在未对齐的 OCV 下测的。
                    align_is_charge = not is_ch
                    pn_align = 'p' if align_is_charge else 'n'
                    fid.write(
                        f"# === Boundary Alignment to {float(V_lst[0]):.3f} V "
                        f"(反向{'充电' if align_is_charge else '放电'}) ===\n")
                    fid.write(f"# Align to: {float(V_lst[0]):.3f} V\ntech: cp\nic: {cls.num2plain(Ic)}\nia: {cls.num2plain(Ia)}\n")
                    fid.write(f"eh: {cls.num2plain(Eh)}\nel: {cls.num2plain(El)}\ntc: {cls.num2plain(Tc)}\nta: {cls.num2plain(Ta)}\npn: {pn_align}\n")
                    fid.write(f"si: {cls.num2plain(si)}\ncl: {cls.num2plain(cl)}\nrun\nsave=GCD-Align\ntsave=GCD-Align\ndelay: {cls.num2plain(delay)}\n\n")

                    pn_s = 'p' if is_ch else 'n'
                    fid.write(f"# Boundary EIS at {float(V_lst[0]):.3f} V\n")
                    fid.write(f"# EIS-{eis_idx}\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-{pn_s}-{eis_idx}\ntsave=EIS-{pn_s}-{eis_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                    eis_idx += 1
                else:
                    skipped.append(("GCD-Align", float(V_lst[0])))

            for k in range(1, len(V_lst)):
                nV = max(El, min(Eh, V_lst[k]))
                if not step_is_valid(nV, is_ch, Eh, El):
                    if is_boundary_target(nV, is_ch, Eh, El):
                        # 边界电位（充电方向 = El / 放电方向 = Eh）：直接测 EIS
                        pn_s = 'p' if is_ch else 'n'
                        fid.write(f"# === Boundary EIS at {float(nV):.3f} V (无需对齐) ===\n")
                        fid.write(f"# EIS-{eis_idx}\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-{pn_s}-{eis_idx}\ntsave=EIS-{pn_s}-{eis_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                        eis_idx += 1
                        cp_idx += 1
                        continue
                    skipped.append((f"CP-{cp_idx}", float(nV)))
                    cp_idx += 1
                    continue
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
                if not step_is_valid(nV, is_ch, Eh, El):
                    if is_boundary_target(nV, is_ch, Eh, El):
                        # 边界电位（充电方向 = El / 放电方向 = Eh）：直接测 EIS
                        pn_s = 'p' if is_ch else 'n'
                        fid.write(f"# === Boundary EIS at {float(nV):.3f} V (无需对齐) ===\n")
                        fid.write(f"# EIS-{eis_idx}\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-{pn_s}-{eis_idx}\ntsave=EIS-{pn_s}-{eis_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                        eis_idx += 1
                        cp_idx += 1
                        continue
                    skipped.append((f"CP-{cp_idx}", float(nV)))
                    cp_idx += 1
                    continue
                fid.write(f"# CP-{cp_idx}\ntech: cp\nic: {cls.num2plain(Ic)}\nia: {cls.num2plain(Ia)}\n")
                fid.write(f"eh: {cls.num2plain(nV if is_ch else Eh)}\nel: {cls.num2plain(El if is_ch else nV)}\ntc: {cls.num2plain(Tc)}\nta: {cls.num2plain(Ta)}\npn: {'p' if is_ch else 'n'}\n")
                fid.write(f"si: {cls.num2plain(si)}\ncl: {cls.num2plain(cl)}\nrun\nsave=GCD-{'p' if is_ch else 'n'}-{cp_idx}\ntsave=GCD-{'p' if is_ch else 'n'}-{cp_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                cp_idx += 1

                pn_s = 'p' if is_ch else 'n'
                fid.write(f"# EIS-{eis_idx}\ntech: imp\neio\nfh: {cls.num2plain(fh)}\nfl: {cls.num2plain(fl)}\namp: {cls.num2plain(amp)}\nqt: {cls.num2plain(qt)}\nrun\nsave=EIS-{pn_s}-{eis_idx}\ntsave=EIS-{pn_s}-{eis_idx}\ndelay: {cls.num2plain(delay)}\n\n")
                eis_idx += 1

        for label, voltage in skipped:
            fid.write(f"# SKIPPED {label}: 目标 {voltage:.4f} V 会产生 eh <= el 的无效指令，已跳过\n")
        return eis_idx, cp_idx

    @classmethod
    def generate_macro(cls, gcd_x: np.ndarray, gcd_y: np.ndarray, save_path: str, params: dict):
        N_total = int(params.get('n_points', 51))
        if N_total % 2 == 0:
            N_total += 1
            
        mode_idx = params.get('mode', 2)
        (seg1_x, seg1_y), (seg2_x, seg2_y) = _split_segments(gcd_x, gcd_y)

        N_charge = (N_total // 2) + 1
        N_discharge_full = N_total - N_charge + 1

        input_v_lims = (params['El'], params['Eh'])

        x1, y1, c1 = cls.extract_target_points(seg1_x, seg1_y, N_charge, mode_idx, input_v_lims)
        x2_f, y2_f, c2 = cls.extract_target_points(seg2_x, seg2_y, N_discharge_full, mode_idx, input_v_lims)
        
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
