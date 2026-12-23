# modules/drt_batch.py
import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QCheckBox, QSpinBox, QRadioButton, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QGridLayout, QDialog, QDialogButtonBox,
                             QColorDialog)
from PyQt6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPixmap
from PyQt6.QtCore import QSize, pyqtSignal
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from core.config import SCHEMA_VERSION, ConfigError, DRTConfig
from core.io import read_eis
import logging

_LOGGER = logging.getLogger(__name__)
from style.export import (DEFAULT_DPI, EXPORT_FORMATS, MAX_DPI, MIN_DPI,
                        describe as describe_export, export_figure)
from style.colors import (DEFAULT_CUSTOM_COLORS, YUAN_CHOICE_KEY, YUAN_PALETTES,
                          YUAN_SERIES_TITLE, is_custom_cmap, is_yuan_colormap,
                          yuan_colormap_name, COLORMAP_CHOICES, format_color,
                          parse_color)
from style.axes import available_font_families
from style.curves import CURVE_STYLES, MARKER_CHOICES
from modules.batch_view import BatchViewMixin, DEFAULT_LABEL_FONT
from modules.batch_worker import (BatchDRTWorker, build_common_grid,
                                  get_valid_input_eis_files,
                                  get_valid_output_drt_files, parse_sort_key)
from modules.settings import load_view_preferences, save_view_preferences

# 兼容旧导入路径：历史上测试与调用方直接从 modules.drt_batch 取这些名字
__all__ = ["ModDrtBatch", "BatchDRTWorker", "build_common_grid",
           "get_valid_input_eis_files", "get_valid_output_drt_files",
           "parse_sort_key", "DEFAULT_LABEL_FONT"]


class ModDrtBatch(BatchViewMixin, QWidget):
    """大批量电化学阻抗谱(EIS)管线式自动化处理与单视窗多谱图叠加可视化模块"""
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.raw_files = []
        self.drt_config = None      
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
        self.btn_load_params = QPushButton("📥 Load Parameters")
        self.btn_load_params.setStyleSheet("font-weight: bold;")
        self.btn_load_params.clicked.connect(self._load_params)
        hb_drt_opt.addWidget(QLabel("Prefix:"))
        hb_drt_opt.addWidget(self.edit_drt_prefix)
        hb_drt_opt.addWidget(self.btn_load_params)

        # 并发处理文件数：1 = 串行（默认，行为与既有版本一致）；>1 时结果完全一致、只是更快。
        # 实现见 core.parallel（进程池优先，受限环境自动退回线程池），GUI 与 drtcli 共用。
        self.lbl_jobs = QLabel("Jobs:")
        self.spin_jobs = QSpinBox()
        self.spin_jobs.setRange(1, max(2, os.cpu_count() or 2))
        self.spin_jobs.setValue(1)
        self.spin_jobs.setMaximumWidth(60)
        self.spin_jobs.setToolTip(
            "并发处理文件数。1 = 串行（默认）；>1 结果完全一致、只是更快。\n"
            "进程池优先，受限环境自动退回线程池（实测 6 谱 jobs=4 约 2.4×）"
        )
        self.cb_resume = QCheckBox("Resume")
        self.cb_resume.setChecked(False)
        self.cb_resume.setToolTip(
            "断点续跑：跳过汇总表里已完成的谱，只补做剩下的；\n"
            "配置与上次不同时会自动整批重跑（避免把不同参数的结果混在一起）"
        )

        self.btn_verify_project = QPushButton("✅ Verify Project")
        self.btn_verify_project.setMaximumWidth(140)
        self.btn_verify_project.setToolTip(
            "检查输出目录的项目清单：参数是否与记录一致、产物是否齐全、清单版本是否兼容"
        )
        self.btn_verify_project.clicked.connect(self._verify_project)

        self.btn_cancel_drt = QPushButton("⏹ Cancel")
        self.btn_cancel_drt.setEnabled(False)
        self.btn_cancel_drt.setMaximumWidth(90)
        self.btn_cancel_drt.setToolTip(
            "取消批处理：已提交的文件会跑完，未开始的不再处理；已完成的谱仍会写出汇总表"
        )
        self.btn_cancel_drt.clicked.connect(self._cancel_batch)
        lay_drt.addLayout(hb_drt_opt)

        # 这些控件单独占一行：一行里塞太多控件会让该行的最小宽度是各控件之和
        # （实测把整块面板的最小宽度撑到 813 px，而侧栏上限只有 450 px）。
        hb_drt_tools = QHBoxLayout()
        hb_drt_tools.addWidget(self.btn_verify_project)
        hb_drt_tools.addWidget(self.cb_resume)
        hb_drt_tools.addWidget(self.lbl_jobs)
        hb_drt_tools.addWidget(self.spin_jobs)
        hb_drt_tools.addWidget(self.btn_cancel_drt)
        hb_drt_tools.addStretch(1)
        lay_drt.addLayout(hb_drt_tools)
        
        self.lbl_param_status = QLabel("Parameters: synced with Single DRT panel")
        self.lbl_param_status.setStyleSheet("color: #0072BD; font-size: 11px; font-weight: bold;")
        lay_drt.addWidget(self.lbl_param_status)
        
        self.btn_run_drt = QPushButton("🚀 Run Batch Pipeline")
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
        
        self.dd_render_style = QComboBox()
        self.dd_render_style.currentTextChanged.connect(self._schedule_render)
        
        self.dd_cmap = QComboBox()
        # 色阶目录集中在 style/colors.py（原来写死在这里）
        for label, key in COLORMAP_CHOICES:
            self.dd_cmap.addItem(label, key)
        # 鸢系列：下拉里只有一个入口；点击它弹出 16 张配色卡的选择窗
        self._yuan_key = YUAN_PALETTES[0][0]
        self._yuan_dialog_choice = None
        self._cmap_previous_index = None
        self._last_cmap_index = self.dd_cmap.currentIndex()
        self.dd_cmap.currentIndexChanged.connect(self._on_cmap_index_changed)
        self.dd_cmap.activated.connect(self._on_cmap_activated)
        
        self._build_plot_settings_dialog()

        # 第一行的按钮：点开就是刚才那些设置
        self._build_curve_dialog()

        self.btn_curve_settings = QPushButton("📈 Curve")
        self.btn_curve_settings.setToolTip(
            "曲线外观：Render Style / 纵向偏移 / 线宽线型 / 标记形状（含球体近似）")
        self.btn_curve_settings.clicked.connect(self._open_curve_settings)
        grid_ctrl.addWidget(self.btn_curve_settings, 0, 5)

        # 导出预览图（格式 + 分辨率可选）
        self.btn_export = QPushButton("💾 Export")
        self.btn_export.setToolTip("把当前预览图导出为 PNG / TIFF / JPEG / PDF / SVG，可选 DPI")
        self.btn_export.clicked.connect(self._open_export_dialog)
        grid_ctrl.addWidget(self.btn_export, 0, 6)

        self._build_export_dialog()

        self.btn_plot_settings = QPushButton("⚙️ Plot Settings")
        self.btn_plot_settings.setToolTip(
            "纵向偏移 / 等比例坐标 / 画框比例 / 色标范围 / 越界颜色 / 曲线样式")
        self.btn_plot_settings.clicked.connect(self._open_plot_settings)
        # Plot 控件已按用户要求取消：改由**双击绘图区**打开（见 _on_figure_double_click）
        self.btn_plot_settings.setVisible(False)

        # 坐标范围：X/Y 的显示上下限（点击弹窗设置）
        self.btn_axis_range = QPushButton("📐 Axes: auto")
        self.btn_axis_range.setToolTip("设置横轴/纵轴的显示范围（对数轴可按 log10 输入）")
        self.btn_axis_range.clicked.connect(self._open_axis_range)
        # Axes 控件已按用户要求取消：双击横轴/纵轴/图面空白即可打开对应窗口
        self.btn_axis_range.setVisible(False)

        self._build_axis_dialogs()

        right_layout.addLayout(grid_ctrl)
        
        self.fig = Figure()
        self.canvas = FigureCanvas(self.fig)
        right_layout.addWidget(self.canvas)

        # 双击颜色条 -> 打开颜色条设置窗（颜色条在渲染时记录到 self._colorbar）
        self._colorbar = None
        self.canvas.mpl_connect("button_press_event", self._on_figure_double_click)

        self._build_colorbar_dialog()

        self.ax = self.fig.add_subplot(111)
        self._update_render_style_options("EIS Data Overlay")

    def _build_axis_dialogs(self):
        """构建 X/Y/Frame 三个轴弹窗与三个标签弹窗（含 _make_dialog 等局部工厂）。"""
        # ---------------- 三个独立窗口：X 轴 / Y 轴 / 画框与比例 ----------------
        # 用户要求：双击横轴弹横轴控制、双击纵轴弹纵轴控制、双击空白处弹 Ratio。
        def _make_dialog(title):
            dialog = QDialog(self)
            dialog.setWindowTitle(title)
            grid = QGridLayout(dialog)
            grid.setContentsMargins(10, 10, 10, 10)
            grid.setSpacing(8)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(dialog.reject)
            buttons.clicked.connect(lambda _: dialog.accept())
            return dialog, grid, buttons

        def _spin(low, high, value, decimals=3, width=100, step=None):
            box = QDoubleSpinBox()
            box.setRange(low, high)
            box.setDecimals(decimals)
            box.setValue(value)
            box.setMaximumWidth(width)
            if step is not None:
                box.setSingleStep(step)
            box.valueChanged.connect(self._schedule_render)
            return box

        # ---- X 轴 ----
        self._x_axis_dialog, xg, xb = _make_dialog("X Axis")
        self.cb_axis_x_manual = QCheckBox("手动 X 范围")
        self.cb_axis_x_manual.stateChanged.connect(self._schedule_render)
        xg.addWidget(self.cb_axis_x_manual, 0, 0, 1, 4)
        xg.addWidget(QLabel("X min"), 1, 0)
        self.spin_axis_x_min = _spin(-1e9, 1e9, -6.0)
        xg.addWidget(self.spin_axis_x_min, 1, 1)
        xg.addWidget(QLabel("X max"), 1, 2)
        self.spin_axis_x_max = _spin(-1e9, 1e9, 2.0)
        xg.addWidget(self.spin_axis_x_max, 1, 3)
        self.cb_axis_x_log10 = QCheckBox("X 按 log10 输入")
        self.cb_axis_x_log10.setChecked(True)
        self.cb_axis_x_log10.setToolTip("勾选：输入 -6~2 表示 1e-6~1e2（τ/f 这类跨数量级的轴）")
        self.cb_axis_x_log10.stateChanged.connect(self._schedule_render)
        xg.addWidget(self.cb_axis_x_log10, 2, 0, 1, 4)
        xg.addWidget(QLabel("X 刻度粗细"), 3, 0)
        self.spin_tick_width_x = _spin(0.1, 10.0, 0.8, decimals=2, width=90, step=0.2)
        xg.addWidget(self.spin_tick_width_x, 3, 1)
        xg.addWidget(QLabel("X 刻度长度"), 3, 2)
        self.spin_tick_len_x = _spin(0.0, 30.0, 3.5, decimals=1, width=90, step=0.5)
        xg.addWidget(self.spin_tick_len_x, 3, 3)
        self.btn_xlabel = QPushButton("🏷️ 横轴标签…")
        self.btn_xlabel.setToolTip("设置横轴标签的内容（支持 $…$ 上下标）、字号与显隐")
        self.btn_xlabel.clicked.connect(lambda: self._xlabel_dialog.exec())
        xg.addWidget(self.btn_xlabel, 4, 0, 1, 2)
        self.cb_show_xtick_labels = QCheckBox("显示横轴刻度数字")
        self.cb_show_xtick_labels.setChecked(True)
        self.cb_show_xtick_labels.stateChanged.connect(self._schedule_render)
        xg.addWidget(self.cb_show_xtick_labels, 4, 2, 1, 2)
        self.cb_x_label_bold = QCheckBox("横轴标签加粗")
        self.cb_x_label_bold.setChecked(True)
        self.cb_x_label_bold.setToolTip("只影响横轴标签（X/Y 可分别设置）")
        self.cb_x_label_bold.stateChanged.connect(self._schedule_render)
        xg.addWidget(self.cb_x_label_bold, 5, 0, 1, 2)
        xg.addWidget(xb, 6, 0, 1, 4)

        # ---- Y 轴 ----
        self._y_axis_dialog, yg, yb = _make_dialog("Y Axis")
        self.cb_axis_y_manual = QCheckBox("手动 Y 范围")
        self.cb_axis_y_manual.stateChanged.connect(self._schedule_render)
        yg.addWidget(self.cb_axis_y_manual, 0, 0, 1, 4)
        yg.addWidget(QLabel("Y min"), 1, 0)
        self.spin_axis_y_min = _spin(-1e9, 1e9, 0.0)
        yg.addWidget(self.spin_axis_y_min, 1, 1)
        yg.addWidget(QLabel("Y max"), 1, 2)
        self.spin_axis_y_max = _spin(-1e9, 1e9, 55.0)
        yg.addWidget(self.spin_axis_y_max, 1, 3)
        self.cb_axis_voltage = QCheckBox("纵轴用电压（初 → 末 → 初）")
        self.cb_axis_voltage.setToolTip(
            "勾选后纵轴由时间序号换成电位，按 电压初→电压末→电压初 的三角扫描映射")
        self.cb_axis_voltage.stateChanged.connect(self._schedule_render)
        yg.addWidget(self.cb_axis_voltage, 2, 0, 1, 4)
        hb_volt = QHBoxLayout()
        self.spin_v_start = _spin(-10.0, 10.0, 1.5, decimals=2, width=90)
        self.spin_v_end = _spin(-10.0, 10.0, 4.3, decimals=2, width=90)
        self.spin_v_back = _spin(-10.0, 10.0, 1.5, decimals=2, width=90)
        for _label, _widget in (("初", self.spin_v_start), ("末", self.spin_v_end),
                                ("回", self.spin_v_back)):
            hb_volt.addWidget(QLabel(_label))
            hb_volt.addWidget(_widget)
        hb_volt.addStretch(1)
        yg.addLayout(hb_volt, 3, 0, 1, 4)
        yg.addWidget(QLabel("上边沿标签下移"), 4, 0)
        self.spin_top_label_shift = _spin(0.0, 1000.0, 0.0, decimals=2, width=90, step=0.5)
        yg.addWidget(self.spin_top_label_shift, 4, 1)
        yg.addWidget(QLabel("下边沿标签上移"), 4, 2)
        self.spin_bottom_label_shift = _spin(0.0, 1000.0, 0.0, decimals=2, width=90, step=0.5)
        yg.addWidget(self.spin_bottom_label_shift, 4, 3)
        yg.addWidget(QLabel("Y 刻度粗细"), 5, 0)
        self.spin_tick_width_y = _spin(0.1, 10.0, 0.8, decimals=2, width=90, step=0.2)
        yg.addWidget(self.spin_tick_width_y, 5, 1)
        yg.addWidget(QLabel("Y 刻度长度"), 5, 2)
        self.spin_tick_len_y = _spin(0.0, 30.0, 3.5, decimals=1, width=90, step=0.5)
        yg.addWidget(self.spin_tick_len_y, 5, 3)
        self.btn_ylabel = QPushButton("🏷️ 纵轴标签…")
        self.btn_ylabel.setToolTip("设置纵轴标签的内容（支持 $…$ 上下标）、字号与显隐")
        self.btn_ylabel.clicked.connect(lambda: self._ylabel_dialog.exec())
        yg.addWidget(self.btn_ylabel, 6, 0, 1, 2)
        self.cb_show_ytick_labels = QCheckBox("显示纵轴刻度数字")
        self.cb_show_ytick_labels.setChecked(True)
        self.cb_show_ytick_labels.stateChanged.connect(self._schedule_render)
        yg.addWidget(self.cb_show_ytick_labels, 6, 2, 1, 2)
        yg.addWidget(QLabel("Y 刻度线"), 7, 0)
        self.dd_y_tick_dir = QComboBox()
        for _label, _value in (("向外", "out"), ("向内", "in"), ("不显示", "none")):
            self.dd_y_tick_dir.addItem(_label, _value)
        self.dd_y_tick_dir.setToolTip("纵轴刻度线的方向；选「不显示」时长设 0")
        self.dd_y_tick_dir.currentIndexChanged.connect(self._schedule_render)
        yg.addWidget(self.dd_y_tick_dir, 7, 1)
        self.cb_y_label_bold = QCheckBox("纵轴标签加粗")
        self.cb_y_label_bold.setChecked(True)
        self.cb_y_label_bold.setToolTip("只影响纵轴标签（X/Y 可分别设置）")
        self.cb_y_label_bold.stateChanged.connect(self._schedule_render)
        yg.addWidget(self.cb_y_label_bold, 7, 2, 1, 2)
        yg.addWidget(yb, 8, 0, 1, 4)

        # ---- 画框与比例 ----
        self._ratio_dialog, rg, rb = _make_dialog("Frame & Ratio")
        rg.addWidget(QLabel("<b>Ratio (H:W):</b>"), 0, 0)
        hb_aspect = QHBoxLayout()
        self.spin_aspect_h = _spin(0.1, 10.0, 3.0, decimals=1, width=90, step=0.5)
        self.spin_aspect_w = _spin(0.1, 10.0, 4.0, decimals=1, width=90, step=0.5)
        hb_aspect.addWidget(self.spin_aspect_h)
        hb_aspect.addWidget(QLabel(":"))
        hb_aspect.addWidget(self.spin_aspect_w)
        hb_aspect.addStretch(1)
        rg.addLayout(hb_aspect, 0, 1, 1, 3)
        rg.addWidget(QLabel("边框粗细"), 1, 0)
        self.spin_spine_width = _spin(0.1, 10.0, 1.0, decimals=2, width=90, step=0.2)
        rg.addWidget(self.spin_spine_width, 1, 1)
        rg.addWidget(QLabel("字体"), 2, 0)
        self.dd_font_family = QComboBox()
        for family in available_font_families():
            self.dd_font_family.addItem(family)
        self.dd_font_family.currentIndexChanged.connect(self._schedule_render)
        rg.addWidget(self.dd_font_family, 2, 1)
        rg.addWidget(QLabel("字号"), 2, 2)
        self.spin_font_size = _spin(1.0, 48.0, 11.0, decimals=1, width=90)
        rg.addWidget(self.spin_font_size, 2, 3)
        self.cb_show_title = QCheckBox("显示标题")
        self.cb_show_title.setChecked(True)
        self.cb_show_title.stateChanged.connect(self._schedule_render)
        rg.addWidget(self.cb_show_title, 3, 0, 1, 2)
        rg.addWidget(rb, 4, 0, 1, 4)

        # ---- 三个标签设置窗（内容支持 $…$ 上下标 / 字号 / 显隐）----
        def _make_label_dialog(title, prefix):
            dialog = QDialog(self)
            dialog.setWindowTitle(title)
            grid = QGridLayout(dialog)
            grid.setContentsMargins(10, 10, 10, 10)
            grid.setSpacing(8)

            edit = QLineEdit()
            edit.setPlaceholderText("留空 = 沿用自动标签；上下标用 $…$，如 $\\tau$ (s)、$H_2O$")
            grid.addWidget(QLabel("<b>内容</b>"), 0, 0)
            grid.addWidget(edit, 0, 1, 1, 3)

            size = QDoubleSpinBox()
            size.setRange(1.0, 48.0)
            size.setDecimals(1)
            size.setValue(11.0)
            size.setMaximumWidth(100)
            size.valueChanged.connect(self._schedule_render)
            grid.addWidget(QLabel("字号"), 1, 0)
            grid.addWidget(size, 1, 1)

            visible = QCheckBox("显示")
            visible.setChecked(True)
            visible.stateChanged.connect(self._schedule_render)
            grid.addWidget(visible, 1, 2, 1, 2)

            # 字体种类：X / Y 标签各自独立
            family = QComboBox()
            for name in available_font_families():
                family.addItem(name)
            family.currentIndexChanged.connect(self._schedule_render)
            grid.addWidget(QLabel("字体"), 2, 0)
            grid.addWidget(family, 2, 1, 1, 3)

            hint = QLabel("支持 mathtext：下标 $H_2O$、上标 $x^{2}$、希腊字母 $\\tau$")
            hint.setStyleSheet("color: #666;")
            grid.addWidget(hint, 3, 0, 1, 4)

            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(dialog.reject)
            buttons.clicked.connect(lambda _: dialog.accept())
            grid.addWidget(buttons, 4, 0, 1, 4)
            edit.editingFinished.connect(self._schedule_render)
            return dialog, edit, size, visible, family

        (self._xlabel_dialog, self.edit_xlabel, self.spin_xlabel_size,
         self.cb_show_xlabel, self.dd_xlabel_font) = _make_label_dialog("X Label", "x")
        (self._ylabel_dialog, self.edit_ylabel, self.spin_ylabel_size,
         self.cb_show_ylabel, self.dd_ylabel_font) = _make_label_dialog("Y Label", "y")
        (self._cbar_label_dialog, self.edit_cbar_label, self.spin_cbar_label_size,
         self.cb_show_cbar_label, self.dd_cbar_label_font) = _make_label_dialog(
            "Colorbar Label", "cbar")

        # 兼容：老的 `_axis_dialog` 指向 X 轴窗口；老的 `cb_axis_manual` 指向 X 轴开关
        self._axis_dialog = self._x_axis_dialog
        self.cb_axis_manual = self.cb_axis_x_manual

    def _build_curve_dialog(self):
        """构建 Curve Settings 弹窗（Render Style / 纵向偏移 / 线型与标记）。"""
        # ---- 曲线控制弹窗（Render Style / 纵向偏移 / Curve Style 都搬进来了）----
        self._curve_dialog = QDialog(self)
        self._curve_dialog.setWindowTitle("Curve Settings")
        curve_grid = QGridLayout(self._curve_dialog)
        curve_grid.setContentsMargins(10, 10, 10, 10)
        curve_grid.setSpacing(8)

        curve_grid.addWidget(QLabel("<b>Render Style</b>"), 0, 0)
        curve_grid.addWidget(self.dd_render_style, 0, 1, 1, 3)

        curve_grid.addWidget(self.cb_y_offset, 1, 0)
        curve_grid.addWidget(self.spin_y_offset, 1, 1)

        # 线：粗细 / 线型 / 透明度
        curve_grid.addWidget(QLabel("线宽"), 2, 0)
        self.spin_line_width = QDoubleSpinBox()
        self.spin_line_width.setRange(0.0, 20.0); self.spin_line_width.setDecimals(2)
        self.spin_line_width.setSingleStep(0.2); self.spin_line_width.setValue(1.2)
        self.spin_line_width.setMaximumWidth(90)
        self.spin_line_width.valueChanged.connect(self._schedule_render)
        curve_grid.addWidget(self.spin_line_width, 2, 1)

        curve_grid.addWidget(QLabel("线型"), 2, 2)
        self.dd_line_style = QComboBox()
        for label, value in (("实线", "-"), ("虚线", "--"), ("点线", ":"), ("点划线", "-.")):
            self.dd_line_style.addItem(label, value)
        self.dd_line_style.currentIndexChanged.connect(self._schedule_render)
        curve_grid.addWidget(self.dd_line_style, 2, 3)

        curve_grid.addWidget(QLabel("透明度"), 3, 0)
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.05, 1.0); self.spin_alpha.setDecimals(2)
        self.spin_alpha.setSingleStep(0.05); self.spin_alpha.setValue(0.85)
        self.spin_alpha.setMaximumWidth(90)
        self.spin_alpha.valueChanged.connect(self._schedule_render)
        curve_grid.addWidget(self.spin_alpha, 3, 1)

        # 点：形状（含"球体（近似）"）/ 大小 / 边宽 —— 与线分开控制
        curve_grid.addWidget(QLabel("标记形状"), 3, 2)
        self.dd_marker_shape = QComboBox()
        for label, _ in MARKER_CHOICES:
            self.dd_marker_shape.addItem(label)
        self.dd_marker_shape.currentIndexChanged.connect(self._schedule_render)
        curve_grid.addWidget(self.dd_marker_shape, 3, 3)

        curve_grid.addWidget(QLabel("标记大小"), 4, 0)
        self.spin_marker_size = QDoubleSpinBox()
        self.spin_marker_size.setRange(0.0, 40.0); self.spin_marker_size.setDecimals(1)
        self.spin_marker_size.setSingleStep(0.5); self.spin_marker_size.setValue(2.4)
        self.spin_marker_size.setMaximumWidth(90)
        self.spin_marker_size.valueChanged.connect(self._schedule_render)
        curve_grid.addWidget(self.spin_marker_size, 4, 1)

        curve_grid.addWidget(QLabel("标记边宽"), 4, 2)
        self.spin_marker_edge = QDoubleSpinBox()
        self.spin_marker_edge.setRange(0.0, 10.0); self.spin_marker_edge.setDecimals(2)
        self.spin_marker_edge.setSingleStep(0.1); self.spin_marker_edge.setValue(0.0)
        self.spin_marker_edge.setMaximumWidth(90)
        self.spin_marker_edge.valueChanged.connect(self._schedule_render)
        curve_grid.addWidget(self.spin_marker_edge, 4, 3)

        curve_grid.addWidget(QLabel("<b>Curve Style</b>"), 5, 0)
        curve_grid.addWidget(self.dd_curve_style, 5, 1, 1, 3)
        self.dd_curve_style.currentIndexChanged.connect(self._apply_curve_preset)

        self.cb_marker_edge = QCheckBox("标记有边")
        self.cb_marker_edge.setChecked(True)
        self.cb_marker_edge.setToolTip("取消勾选后标记不描边（球体近似也会去掉暗边）")
        self.cb_marker_edge.stateChanged.connect(self._schedule_render)
        curve_grid.addWidget(self.cb_marker_edge, 6, 0, 1, 2)

        curve_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        curve_buttons.rejected.connect(self._curve_dialog.reject)
        curve_buttons.clicked.connect(lambda _: self._curve_dialog.accept())
        # 行号不重叠（Close 从第 6 行下移到第 7 行）
        curve_grid.addWidget(curve_buttons, 7, 0, 1, 4)

    def _build_export_dialog(self):
        """构建 Export Preview 弹窗（格式 / DPI / 透明背景）。"""
        # 导出设置弹窗
        self._export_dialog = QDialog(self)
        self._export_dialog.setWindowTitle("Export Preview")
        export_grid = QGridLayout(self._export_dialog)
        export_grid.setContentsMargins(10, 10, 10, 10)
        export_grid.setSpacing(8)

        export_grid.addWidget(QLabel("<b>格式</b>"), 0, 0)
        self.dd_export_format = QComboBox()
        for label, _suffix, _fmt, _bitmap in EXPORT_FORMATS:
            self.dd_export_format.addItem(label)
        export_grid.addWidget(self.dd_export_format, 0, 1, 1, 3)

        export_grid.addWidget(QLabel("<b>分辨率 (DPI)</b>"), 1, 0)
        self.spin_export_dpi = QSpinBox()
        self.spin_export_dpi.setRange(MIN_DPI, MAX_DPI)
        self.spin_export_dpi.setSingleStep(50)
        self.spin_export_dpi.setValue(DEFAULT_DPI)
        self.spin_export_dpi.setMaximumWidth(110)
        export_grid.addWidget(self.spin_export_dpi, 1, 1)

        self.cb_export_transparent = QCheckBox("透明背景（JPEG 不支持）")
        export_grid.addWidget(self.cb_export_transparent, 1, 2, 1, 2)

        self.label_export_hint = QLabel("")
        self.label_export_hint.setStyleSheet("color: #666;")
        export_grid.addWidget(self.label_export_hint, 2, 0, 1, 4)

        export_buttons = QDialogButtonBox()
        self.btn_export_save = export_buttons.addButton("选择位置并导出…",
                                                        QDialogButtonBox.ButtonRole.AcceptRole)
        self.btn_export_save.clicked.connect(self._export_preview)
        export_buttons.addButton(QDialogButtonBox.StandardButton.Close)
        export_buttons.rejected.connect(self._export_dialog.reject)
        export_buttons.clicked.connect(lambda _: self._export_dialog.accept())
        export_grid.addWidget(export_buttons, 3, 0, 1, 4)

        self.dd_export_format.currentIndexChanged.connect(self._refresh_export_hint)
        self.cb_export_transparent.stateChanged.connect(self._refresh_export_hint)
        self._refresh_export_hint()

    def _build_plot_settings_dialog(self):
        """构建 Plot Settings 弹窗（色阶/反转/色标范围/越界颜色/等比例/网格）。"""
        # 绘图相关的所有设置收进一个弹窗；第一行只留一个按钮（用户要求）
        self._plot_settings_dialog = QDialog(self)
        self._plot_settings_dialog.setWindowTitle("Plot Settings")
        plot_grid = QGridLayout(self._plot_settings_dialog)
        plot_grid.setContentsMargins(10, 10, 10, 10)
        plot_grid.setSpacing(8)

        plot_grid.addWidget(QLabel("<b>Colormap:</b>"), 0, 0)
        plot_grid.addWidget(self.dd_cmap, 0, 1)

        # 反转配色：只对内置色阶有意义（自定义渐变的颜色顺序是用户指定的）
        self.cb_reverse_cmap = QCheckBox("反转配色（冷 ↔ 暖）")
        self.cb_reverse_cmap.setToolTip(
            "把有色阶的着色顺序倒过来；自定义双色/三色渐变不受影响（那时会禁用）")
        self.cb_reverse_cmap.stateChanged.connect(self._schedule_render)
        plot_grid.addWidget(self.cb_reverse_cmap, 1, 0, 1, 2)

        # 自定义渐变：双色 / 三色合并成一个控件，点它弹出设置窗
        self._custom_colors = list(DEFAULT_CUSTOM_COLORS)
        self._custom_mode = "two"        # "two" 或 "three"
        self.btn_custom_cmap = QPushButton("🎨 自定义渐变…")
        self.btn_custom_cmap.setToolTip("设置双色或三色渐变（起点/中间/终点颜色）")
        self.btn_custom_cmap.clicked.connect(self._open_custom_cmap_dialog)
        plot_grid.addWidget(self.btn_custom_cmap, 1, 2)
        self.label_custom_hint = QLabel("（选“自定义渐变”后可用）")
        plot_grid.addWidget(self.label_custom_hint, 1, 3)

        self._build_custom_cmap_dialog()
        self.dd_cmap.currentIndexChanged.connect(self._refresh_custom_color_buttons)
        self._refresh_custom_color_buttons()

        self.cb_y_offset = QCheckBox("纵向等间隔偏移 (Vertical offset)")
        self.cb_y_offset.setToolTip(
            "每条谱在纵轴上上移 i×Δ（2D 瀑布/堆叠式），谱多时比全叠在一起好读；"
            "开启后自动退出等比例坐标（纵轴不再是纯 -Z''）。"
        )
        self.cb_y_offset.stateChanged.connect(self._schedule_render)

        self.spin_y_offset = QDoubleSpinBox()
        self.spin_y_offset.setRange(0.0, 1e6); self.spin_y_offset.setDecimals(1)
        self.spin_y_offset.setValue(200.0); self.spin_y_offset.setSingleStep(25.0)
        self.spin_y_offset.setMaximumWidth(90)
        self.spin_y_offset.setToolTip("相邻谱的纵向间隔 Δ（Ω）")
        self.spin_y_offset.valueChanged.connect(self._schedule_render)

        self.cb_equal_aspect = QCheckBox("等比例坐标 (Equal aspect)")
        self.cb_equal_aspect.setChecked(True)
        self.cb_equal_aspect.setToolTip(
            "勾选后横纵轴按同一物理比例绘制（Nyquist 弧不会被竖向拉长）；"
            "取消勾选则用下面的 Ratio (H:W) 决定画框形状。"
        )
        self.cb_equal_aspect.stateChanged.connect(self._schedule_render)
        plot_grid.addWidget(self.cb_equal_aspect, 2, 0, 1, 2)

        # ---- 色标范围与"超出范围的颜色"（逻辑在 style/colors.py） ----
        self.cb_cbar_manual = QCheckBox("手动色标范围")
        self.cb_cbar_manual.setToolTip(
            "勾选后按下面的最小/最大值定色标；超出范围的值用边界颜色渲染"
            "（高于最大值 = 最大值颜色，低于最小值 = 最小值颜色），这是默认行为。")
        self.cb_cbar_manual.stateChanged.connect(self._schedule_render)
        plot_grid.addWidget(self.cb_cbar_manual, 3, 0)

        hb_cbar = QHBoxLayout()
        self.spin_cbar_min = QDoubleSpinBox(); self.spin_cbar_min.setRange(-1e9, 1e9)
        self.spin_cbar_min.setDecimals(2); self.spin_cbar_min.setValue(0.0)
        self.spin_cbar_min.setMaximumWidth(90)
        self.spin_cbar_max = QDoubleSpinBox(); self.spin_cbar_max.setRange(-1e9, 1e9)
        self.spin_cbar_max.setDecimals(2); self.spin_cbar_max.setValue(20.0)
        self.spin_cbar_max.setMaximumWidth(90)
        self.spin_cbar_min.valueChanged.connect(self._schedule_render)
        self.spin_cbar_max.valueChanged.connect(self._schedule_render)
        hb_cbar.addWidget(QLabel("min"))
        hb_cbar.addWidget(self.spin_cbar_min)
        hb_cbar.addWidget(QLabel("max"))
        hb_cbar.addWidget(self.spin_cbar_max)
        plot_grid.addLayout(hb_cbar, 3, 1, 1, 3)

        self.edit_under = QLineEdit()
        self.edit_under.setPlaceholderText("低于下限的颜色（HEX / R,G,B，空=色阶首色）")
        self.edit_under.editingFinished.connect(self._schedule_render)
        btn_pick_under = QPushButton("🎨"); btn_pick_under.setMaximumWidth(34)
        btn_pick_under.setToolTip("用取色器选择低于范围的颜色")
        btn_pick_under.clicked.connect(lambda: self._pick_color(self.edit_under))

        self.edit_over = QLineEdit()
        self.edit_over.setPlaceholderText("高于上限的颜色（HEX / R,G,B，空=色阶末色）")
        self.edit_over.editingFinished.connect(self._schedule_render)
        btn_pick_over = QPushButton("🎨"); btn_pick_over.setMaximumWidth(34)
        btn_pick_over.setToolTip("用取色器选择高于范围的颜色")
        btn_pick_over.clicked.connect(lambda: self._pick_color(self.edit_over))

        hb_under = QHBoxLayout()
        hb_under.addWidget(QLabel("under")); hb_under.addWidget(self.edit_under)
        hb_under.addWidget(btn_pick_under)
        plot_grid.addLayout(hb_under, 4, 0, 1, 3)

        hb_over = QHBoxLayout()
        hb_over.addWidget(QLabel("over")); hb_over.addWidget(self.edit_over)
        hb_over.addWidget(btn_pick_over)
        plot_grid.addLayout(hb_over, 4, 3, 1, 3)

        self.dd_curve_style = QComboBox()
        for style_name in CURVE_STYLES:
            self.dd_curve_style.addItem(style_name)
        self.dd_curve_style.currentIndexChanged.connect(self._schedule_render)

        # 网格：热图默认不画虚线网格（用户要求），需要时可在这里打开
        self.cb_show_grid = QCheckBox("显示虚线网格 (Grid)")
        self.cb_show_grid.setChecked(False)
        self.cb_show_grid.setToolTip(
            "默认关闭：2D 热图上的虚线网格会盖住色块。需要时可勾选。")
        self.cb_show_grid.stateChanged.connect(self._schedule_render)
        plot_grid.addWidget(self.cb_show_grid, 6, 0, 1, 4)

        plot_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        plot_buttons.rejected.connect(self._plot_settings_dialog.reject)
        plot_buttons.clicked.connect(lambda _: self._plot_settings_dialog.accept())
        # 注意：Close 必须在**另一行**（第 7 行）。之前它和网格开关同在 (6,0,1,4)，
        # 按钮叠在勾选框上，导致"显示虚线网格"根本点不到。
        plot_grid.addWidget(plot_buttons, 7, 0, 1, 4)
        self._build_yuan_palette_dialog()

    def _update_render_style_options(self, view_text):
        self.dd_render_style.blockSignals(True)
        self.dd_render_style.clear()
        if view_text == "EIS Data Overlay":
            self.dd_render_style.addItems(["Plane Curve (平面曲线)",
                                            "Nyquist Overlay (序列彩色叠加)",
                                            "3D Waterfall Point-Line (三维瀑布点线)"])
        else:
            self.dd_render_style.addItems(["Plane Curve (平面曲线)", "2D Map (二维图)",
                                            "Ridge Plot (山脉图)",
                                            "3D Relief (立体阴影面)"])
        self.dd_render_style.blockSignals(False)
        self._render_current_view()

    def _open_axis_range(self):
        """按钮/默认入口：打开 X 轴窗口（Y 轴与画框各自有独立入口）。"""
        self._refresh_axis_button()
        self._x_axis_dialog.exec()

    def _open_x_axis_dialog(self):
        self._x_axis_dialog.exec()

    def _open_y_axis_dialog(self):
        self._y_axis_dialog.exec()

    def _open_ratio_dialog(self):
        self._ratio_dialog.exec()








    def _open_curve_settings(self):
        self._curve_dialog.exec()

    def _apply_curve_preset(self, *_):
        """预设只是快捷方式：把预设值填进线/点控件，最终以控件为准。"""
        name = self.dd_curve_style.currentText() if hasattr(self, "dd_curve_style") else None
        preset = CURVE_STYLES.get(name)
        if preset is None or not hasattr(self, "spin_line_width"):
            return
        self.spin_line_width.setValue(preset.linewidth)
        self.spin_marker_size.setValue(preset.markersize or 0.0)
        self.spin_alpha.setValue(preset.alpha)
        marker_label = "无标记" if not preset.marker else "圆点"
        index = self.dd_marker_shape.findText(marker_label)
        if index >= 0:
            self.dd_marker_shape.setCurrentIndex(index)

    def _open_plot_settings(self):
        self._refresh_plot_settings_button()
        self._plot_settings_dialog.exec()

    # ------------------------------------------------ 鸢系列配色选择
    def _on_cmap_index_changed(self, index):
        """Colormap 变更：记录进入鸢系列前的色阶（取消时回退），并触发防抖渲染。"""
        previous = getattr(self, "_last_cmap_index", None)
        data = self.dd_cmap.itemData(index)
        previous_data = (self.dd_cmap.itemData(previous)
                         if previous is not None else None)
        if data == YUAN_CHOICE_KEY:
            if previous_data != YUAN_CHOICE_KEY:
                self._cmap_previous_index = previous
        else:
            self._cmap_previous_index = None
        self._last_cmap_index = index
        self._schedule_render()

    def _on_cmap_activated(self, index):
        """用户在下拉里点"鸢系列"时弹出配色选择窗，而不是直接展开/直接上色。"""
        if self.dd_cmap.itemData(index) != YUAN_CHOICE_KEY:
            return
        self._yuan_dialog_choice = None
        self._open_yuan_palette_dialog()
        if self._yuan_dialog_choice is None:
            # 没选配色就关窗：回到点击鸢系列之前的色阶
            previous = getattr(self, "_cmap_previous_index", None)
            if previous is not None and previous != index:
                self.dd_cmap.blockSignals(True)
                self.dd_cmap.setCurrentIndex(previous)
                self.dd_cmap.blockSignals(False)
                self._last_cmap_index = previous
                self._cmap_previous_index = None
                self._schedule_render()

    def _build_yuan_palette_dialog(self):
        """鸢系列配色选择窗：16 张配色卡各有一个色带预览按钮，点击即应用。"""
        self._yuan_palette_dialog = QDialog(self)
        self._yuan_palette_dialog.setWindowTitle("鸢系列配色")
        lay = QVBoxLayout(self._yuan_palette_dialog)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)
        lay.addWidget(QLabel("选择《代号鸢》角色配色（点击色带即应用，可连续试色；点 Close 关闭）："))
        grid = QGridLayout()
        grid.setSpacing(6)
        self._yuan_buttons = {}
        for index, (key, name, colors) in enumerate(YUAN_PALETTES):
            button = QPushButton(name)
            button.setIcon(self._make_palette_icon(colors))
            button.setIconSize(QSize(84, 18))
            # 色带预览与名字靠按钮左侧对齐（默认会整体居中）
            button.setStyleSheet("text-align: left; padding: 4px 8px;")
            button.setToolTip(f"{YUAN_SERIES_TITLE} · {name}（{len(colors)} 色）")
            button.clicked.connect(lambda _=False, k=key: self._choose_yuan_palette(k))
            grid.addWidget(button, index // 4, index % 4)
            self._yuan_buttons[key] = button
        lay.addLayout(grid)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self._yuan_palette_dialog.reject)
        buttons.clicked.connect(lambda _: self._yuan_palette_dialog.accept())
        lay.addWidget(buttons)
        self._refresh_yuan_palette_buttons()

    @staticmethod
    def _make_palette_icon(colors, width=84, height=18):
        """把配色卡画成水平色带（QIcon），用于选择窗里的预览。"""
        pixmap = QPixmap(width, height)
        pixmap.fill(QColor("#FFFFFF"))
        painter = QPainter(pixmap)
        gradient = QLinearGradient(0, 0, width, 0)
        last = max(1, len(colors) - 1)
        for position, hex_color in enumerate(colors):
            gradient.setColorAt(position / last, QColor(hex_color))
        painter.fillRect(0, 0, width, height, gradient)
        painter.end()
        return QIcon(pixmap)

    def _refresh_yuan_palette_buttons(self):
        current = getattr(self, "_yuan_key", None)
        for key, button in getattr(self, "_yuan_buttons", {}).items():
            name = yuan_colormap_name(key) or key
            button.setText(f"✓ {name}" if key == current else name)

    def _refresh_yuan_item_label(self):
        """把下拉里的"鸢系列"入口文字更新为当前选中的配色。"""
        index = self.dd_cmap.findData(YUAN_CHOICE_KEY)
        if index < 0:
            return
        name = yuan_colormap_name(self._yuan_key) or YUAN_SERIES_TITLE
        colors = next((cols for key, _name, cols in YUAN_PALETTES
                       if key == self._yuan_key), ())
        label = f"鸢系列 · {name}"
        if colors and "色）" not in name:
            label += f"（{len(colors)} 色）"
        self.dd_cmap.setItemText(index, label)

    def _open_yuan_palette_dialog(self):
        """弹出鸢系列配色选择窗（模态）。"""
        self._refresh_yuan_palette_buttons()
        self._yuan_palette_dialog.exec()

    def _choose_yuan_palette(self, key):
        """选定一张鸢系列配色卡：立即生效、更新入口文字并重绘。"""
        if not is_yuan_colormap(key):
            return
        self._yuan_dialog_choice = key
        self._yuan_key = key
        yuan_index = self.dd_cmap.findData(YUAN_CHOICE_KEY)
        if yuan_index >= 0:
            self.dd_cmap.blockSignals(True)
            self.dd_cmap.setCurrentIndex(yuan_index)
            self.dd_cmap.blockSignals(False)
            self._last_cmap_index = yuan_index
        self._cmap_previous_index = None
        self._refresh_yuan_item_label()
        self._refresh_yuan_palette_buttons()
        self._render_current_view()

    # ------------------------------------------------ 绘图/视图设置持久化
    _VIEW_CHECKBOXES = (
        "cb_reverse_cmap", "cb_y_offset", "cb_equal_aspect", "cb_cbar_manual",
        "cb_show_grid", "cb_marker_edge",
        "cb_axis_x_manual", "cb_axis_x_log10", "cb_show_xtick_labels", "cb_x_label_bold",
        "cb_axis_y_manual", "cb_axis_voltage", "cb_show_ytick_labels", "cb_y_label_bold",
        "cb_show_title", "cb_show_xlabel", "cb_show_ylabel", "cb_show_cbar_label",
        "cb_cbar_flat",
    )
    _VIEW_SPINBOXES = (
        "spin_y_offset", "spin_cbar_min", "spin_cbar_max", "spin_line_width",
        "spin_alpha", "spin_marker_size", "spin_marker_edge",
        "spin_axis_x_min", "spin_axis_x_max", "spin_tick_width_x", "spin_tick_len_x",
        "spin_axis_y_min", "spin_axis_y_max", "spin_v_start", "spin_v_end", "spin_v_back",
        "spin_top_label_shift", "spin_bottom_label_shift",
        "spin_tick_width_y", "spin_tick_len_y",
        "spin_aspect_h", "spin_aspect_w", "spin_spine_width", "spin_font_size",
        "spin_xlabel_size", "spin_ylabel_size", "spin_cbar_label_size",
        "spin_cbar_tick_step", "spin_cbar_tick_len", "spin_cbar_tick_width",
        "spin_cbar_tick_font_size", "spin_cbar_pad", "spin_cbar_shrink",
    )
    _VIEW_LINEEDITS = ("edit_under", "edit_over", "edit_xlabel", "edit_ylabel",
                       "edit_cbar_label")
    _VIEW_COMBOS_DATA = ("dd_cmap", "dd_line_style", "dd_y_tick_dir", "dd_cbar_tick_dir")
    _VIEW_COMBOS_TEXT = (
        "dd_render_style", "dd_marker_shape", "dd_curve_style", "dd_font_family",
        "dd_xlabel_font", "dd_ylabel_font", "dd_cbar_label_font", "dd_cbar_font",
        "dd_eis_x", "dd_eis_y", "dd_drt_x", "dd_drt_y",
    )

    @staticmethod
    def _truthy(value) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)

    def collect_view_settings(self) -> dict:
        """当前预览的绘图/视图设置（色标范围、轴范围、标签、曲线样式…）。

        用于存 QSettings 与写入项目清单（不影响反演数值）。
        """
        values = {"dd_panel_view": str(self.dd_panel_view.currentText())}
        for name in self._VIEW_CHECKBOXES:
            widget = getattr(self, name, None)
            if widget is not None:
                values[name] = bool(widget.isChecked())
        for name in self._VIEW_SPINBOXES:
            widget = getattr(self, name, None)
            if widget is not None:
                values[name] = float(widget.value())
        for name in self._VIEW_LINEEDITS:
            widget = getattr(self, name, None)
            if widget is not None:
                values[name] = str(widget.text())
        for name in self._VIEW_COMBOS_DATA:
            widget = getattr(self, name, None)
            if widget is not None:
                values[name] = widget.currentData()
        for name in self._VIEW_COMBOS_TEXT:
            widget = getattr(self, name, None)
            if widget is not None:
                values[name] = str(widget.currentText())
        values["custom_mode"] = str(getattr(self, "_custom_mode", "two"))
        values["custom_colors"] = [str(color) for color in
                                   getattr(self, "_custom_colors", [])]
        values["cbar_tick_color"] = str(getattr(self, "_cbar_tick_color", ""))
        values["yuan_palette"] = str(getattr(self, "_yuan_key", YUAN_PALETTES[0][0]))
        return values

    def apply_view_settings(self, values) -> int:
        """把保存的视图设置回填到控件；未知/非法值忽略，返回应用项数。

        回填期间屏蔽控件信号（避免一次恢复触发几十次重绘），最后统一渲染一次。
        """
        values = dict(values or {})
        if not values:
            return 0
        applied = 0

        # 先切 Display View：它决定 Render Style 的可选项（会重建下拉项并渲染一次）
        view_text = values.get("dd_panel_view")
        if view_text is not None:
            index = self.dd_panel_view.findText(str(view_text))
            if index >= 0:
                if index != self.dd_panel_view.currentIndex():
                    self.dd_panel_view.setCurrentIndex(index)
                applied += 1

        targets, setters = [], []
        for name in self._VIEW_CHECKBOXES:
            widget = getattr(self, name, None)
            if widget is not None and name in values:
                targets.append(widget)
                setters.append(lambda w=widget, v=values[name]:
                               w.setChecked(self._truthy(v)))
        for name in self._VIEW_SPINBOXES:
            widget = getattr(self, name, None)
            if widget is None or name not in values:
                continue
            try:
                number = float(values[name])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(number):
                continue
            targets.append(widget)
            setters.append(lambda w=widget, v=number: w.setValue(v))
        for name in self._VIEW_LINEEDITS:
            widget = getattr(self, name, None)
            if widget is not None and name in values:
                targets.append(widget)
                setters.append(lambda w=widget, v=str(values[name]): w.setText(v))
        for name in self._VIEW_COMBOS_DATA:
            widget = getattr(self, name, None)
            if widget is None or name not in values:
                continue
            index = widget.findData(values[name])
            if index < 0:
                index = widget.findData(str(values[name]))
            if index >= 0:
                targets.append(widget)
                setters.append(lambda w=widget, i=index: w.setCurrentIndex(i))
        for name in self._VIEW_COMBOS_TEXT:
            widget = getattr(self, name, None)
            if widget is None or name not in values:
                continue
            index = widget.findText(str(values[name]))
            if index >= 0:
                targets.append(widget)
                setters.append(lambda w=widget, i=index: w.setCurrentIndex(i))

        for widget in targets:
            widget.blockSignals(True)
        try:
            for setter in setters:
                try:
                    setter()
                    applied += 1
                except Exception as exc:       # noqa: BLE001 - 单个控件失败不中断其余
                    _LOGGER.debug("恢复视图控件失败（忽略）：%s", exc)
        finally:
            for widget in targets:
                widget.blockSignals(False)

        mode = str(values.get("custom_mode", "") or "")
        if mode in ("two", "three"):
            self._custom_mode = mode
            for radio, flag in ((getattr(self, "rb_custom_two", None), mode == "two"),
                                (getattr(self, "rb_custom_three", None), mode == "three")):
                if radio is not None:
                    radio.blockSignals(True)
                    radio.setChecked(flag)
                    radio.blockSignals(False)
            applied += 1

        colors = values.get("custom_colors")
        if isinstance(colors, (list, tuple)) and 2 <= len(colors) <= 3:
            current = list(getattr(self, "_custom_colors", DEFAULT_CUSTOM_COLORS))
            for index, color in enumerate(colors):
                if parse_color(str(color)) is not None:
                    current[index] = str(color)
            self._custom_colors = current[:3]
            applied += 1

        if "cbar_tick_color" in values:
            self._cbar_tick_color = str(values.get("cbar_tick_color") or "")
            if hasattr(self, "btn_cbar_tick_color"):
                self.btn_cbar_tick_color.setText(self._cbar_tick_color or "默认黑")
            applied += 1

        # 鸢系列：下拉项只存"yuan"，具体配色单独保存（旧设置没有该键时保留当前配色）
        yuan_palette = values.get("yuan_palette")
        if isinstance(yuan_palette, str) and is_yuan_colormap(yuan_palette):
            self._yuan_key = yuan_palette
            applied += 1
        self._last_cmap_index = self.dd_cmap.currentIndex()
        self._cmap_previous_index = None
        if self.dd_cmap.currentData() == YUAN_CHOICE_KEY:
            self._refresh_yuan_item_label()
        self._refresh_yuan_palette_buttons()

        self._refresh_custom_color_buttons()
        self._render_current_view()
        return applied

    def restore_view_settings(self) -> int:
        """从 QSettings 恢复上次的视图设置（主窗口在模块实例化后调用）。"""
        try:
            values = load_view_preferences()
        except Exception as exc:               # noqa: BLE001 - 读设置失败不应阻止程序打开
            _LOGGER.debug("读取视图设置失败（忽略）：%s", exc)
            return 0
        if not values:
            return 0
        try:
            return self.apply_view_settings(values)
        except Exception as exc:               # noqa: BLE001 - 视图恢复失败只记日志
            _LOGGER.debug("恢复视图设置失败（忽略）：%s", exc)
            return 0

    def save_view_settings(self) -> None:
        """把当前视图设置写入 QSettings（主窗口关闭时调用）。"""
        try:
            save_view_preferences(self.collect_view_settings())
        except Exception as exc:               # noqa: BLE001 - 写设置失败不应阻止退出
            _LOGGER.debug("保存视图设置失败（忽略）：%s", exc)


    def _pick_cbar_tick_color(self):
        """给颜色条刻度线选颜色。

        注意：**每次点击都打开取色器**。早先做成"再点一次=恢复默认"的开关，
        用户选完颜色又点了一下确认，结果颜色被清掉，看起来像"选择失效"。
        """
        initial = QColor(self._cbar_tick_color) if self._cbar_tick_color else QColor("#000000")
        chosen = QColorDialog.getColor(initial, self, "选择刻度线颜色")
        if not chosen.isValid():
            return
        self._cbar_tick_color = chosen.name()
        self.btn_cbar_tick_color.setText(self._cbar_tick_color)
        self._render_current_view()

    def _reset_cbar_tick_color(self):
        """恢复默认黑色刻度线。"""
        self._cbar_tick_color = ""
        self.btn_cbar_tick_color.setText("默认黑")
        self._render_current_view()

    def _pick_color(self, target: QLineEdit):
        """取色器选颜色，写回文本框（HEX）；空值表示用色阶自身的边界色。"""
        current = parse_color(target.text()) or (0.0, 0.0, 0.0, 1.0)
        chosen = QColorDialog.getColor(QColor.fromRgbF(*current), self, "选择超出范围的颜色")
        if chosen.isValid():
            target.setText(format_color(chosen.getRgbF()))
            self._render_current_view()

    def _build_custom_cmap_dialog(self):
        """双色/三色渐变的设置窗：模式单选 + 三个取色按钮。"""
        self._custom_cmap_dialog = QDialog(self)
        self._custom_cmap_dialog.setWindowTitle("Custom Gradient")
        grid = QGridLayout(self._custom_cmap_dialog)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setSpacing(8)

        self.rb_custom_two = QRadioButton("双色（起点 → 终点）")
        self.rb_custom_three = QRadioButton("三色（起点 → 中间 → 终点）")
        self.rb_custom_two.setChecked(True)
        for radio in (self.rb_custom_two, self.rb_custom_three):
            radio.toggled.connect(self._on_custom_mode_changed)
        grid.addWidget(self.rb_custom_two, 0, 0, 1, 4)
        grid.addWidget(self.rb_custom_three, 1, 0, 1, 4)

        hb_colors = QHBoxLayout()
        self.btn_custom_colors = []
        for slot in range(3):
            button = QPushButton()
            button.setFixedSize(40, 26)
            button.setToolTip(("起点颜色" if slot == 0 else
                               "中间颜色（仅三色）" if slot == 1 else "终点颜色"))
            button.clicked.connect(lambda _=False, index=slot: self._pick_custom_color(index))
            hb_colors.addWidget(button)
            self.btn_custom_colors.append(button)
        hb_colors.addStretch(1)
        grid.addLayout(hb_colors, 2, 0, 1, 4)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self._custom_cmap_dialog.reject)
        buttons.clicked.connect(lambda _: self._custom_cmap_dialog.accept())
        grid.addWidget(buttons, 3, 0, 1, 4)

    def _open_custom_cmap_dialog(self):
        if not self._custom_cmap_selected():
            self.log_ready.emit("ℹ️ 请先把 Colormap 选成“自定义渐变（双色 / 三色）”。")
            return
        self._refresh_custom_color_buttons()
        self._custom_cmap_dialog.exec()

    def _on_custom_mode_changed(self, *_):
        """单选切换：双色只用前两个颜色，三色才用中间色。"""
        self._custom_mode = "three" if self.rb_custom_three.isChecked() else "two"
        self._refresh_custom_color_buttons()

    # ---------------------------------------------------------- 自定义渐变
    def _custom_cmap_selected(self) -> bool:
        key = self.dd_cmap.currentData() if hasattr(self, "dd_cmap") else None
        return is_custom_cmap(key)


    def _pick_custom_color(self, slot: int):
        """取色器：把第 slot 个渐变色写进状态与按钮。"""
        current = parse_color(self._custom_colors[slot]) or (0.0, 0.0, 0.0, 1.0)
        chosen = QColorDialog.getColor(QColor.fromRgbF(*current), self, "选择渐变色")
        if chosen.isValid():
            self._custom_colors[slot] = format_color(chosen.getRgbF())
            self._refresh_custom_color_buttons()
            self._render_current_view()




    def _open_export_dialog(self):
        self._refresh_export_hint()
        self._export_dialog.exec()

    def _export_format_entry(self):
        """当前选中的导出格式：(label, suffix, fmt, is_bitmap)。"""
        index = self.dd_export_format.currentIndex() if hasattr(self, "dd_export_format") else 0
        if 0 <= index < len(EXPORT_FORMATS):
            return EXPORT_FORMATS[index]
        return EXPORT_FORMATS[0]

    def _refresh_export_hint(self, *_):
        """把当前格式的要点提示出来（位图看 DPI，矢量与 DPI 无关；JPEG 无透明）。"""
        if not hasattr(self, "label_export_hint"):
            return
        _label, _suffix, fmt, is_bitmap = self._export_format_entry()
        dpi = self.spin_export_dpi.value() if hasattr(self, "spin_export_dpi") else DEFAULT_DPI
        if is_bitmap:
            text = f"位图：输出像素 = 图幅(英寸) × {dpi} dpi；调整 DPI 会改变像素尺寸。"
        else:
            text = f"{fmt.upper()} 是矢量格式，缩放不失真；DPI 只影响内嵌位图。"
        if self.cb_export_transparent.isChecked():
            text += ("  JPEG 不支持透明，会被改为白底。"
                     if fmt in ("jpg", "jpeg") else "  透明背景已开启。")
        self.label_export_hint.setText(text)

    def _export_preview(self):
        """选文件并导出当前预览图；失败时弹提示而不是静默。"""
        if getattr(self, "fig", None) is None:
            QMessageBox.warning(self, "导出失败", "当前没有可导出的图，请先渲染预览。")
            return
        _label, suffix, fmt, _is_bitmap = self._export_format_entry()
        default_name = os.path.join(os.getcwd(), f"DRT_preview{suffix}")
        path, _selected = QFileDialog.getSaveFileName(
            self, "导出预览图", default_name, f"*{suffix};;All Files (*)")
        if not path:
            return
        try:
            result = export_figure(
                self.fig, path, dpi=self.spin_export_dpi.value(), fmt=fmt,
                transparent=self.cb_export_transparent.isChecked())
        except Exception as error:
            QMessageBox.critical(self, "导出失败", f"写文件时出错：{error}")
            return
        message = describe_export(result)
        self.log_ready.emit(f"💾 {message}")
        QMessageBox.information(self, "导出完成", message)
        self._export_dialog.accept()

    def _build_colorbar_dialog(self):
        """颜色条设置窗（双击颜色条打开）。"""
        self._colorbar_dialog = QDialog(self)
        self._colorbar_dialog.setWindowTitle("Colorbar Settings")
        grid = QGridLayout(self._colorbar_dialog)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setSpacing(8)

        self.cb_cbar_flat = QCheckBox("平头（不显示两端箭头）")
        self.cb_cbar_flat.setChecked(False)
        self.cb_cbar_flat.setToolTip("勾选后色条两端齐平；改这个会触发重绘（箭头在创建时决定）")
        self.cb_cbar_flat.stateChanged.connect(self._schedule_render)
        grid.addWidget(self.cb_cbar_flat, 0, 0, 1, 4)

        grid.addWidget(QLabel("刻度间隔"), 1, 0)
        self.spin_cbar_tick_step = QDoubleSpinBox()
        self.spin_cbar_tick_step.setRange(0.0, 1e9)
        self.spin_cbar_tick_step.setDecimals(3)
        self.spin_cbar_tick_step.setValue(0.0)
        self.spin_cbar_tick_step.setMaximumWidth(110)
        self.spin_cbar_tick_step.setToolTip("0 = 自动；例如填 50 就得到 0、50、100 …")
        self.spin_cbar_tick_step.valueChanged.connect(self._schedule_render)
        grid.addWidget(self.spin_cbar_tick_step, 1, 1)
        grid.addWidget(QLabel("（0 = 自动）"), 1, 2, 1, 2)

        grid.addWidget(QLabel("刻度长度"), 2, 0)
        self.spin_cbar_tick_len = QDoubleSpinBox()
        self.spin_cbar_tick_len.setRange(0.0, 30.0)
        self.spin_cbar_tick_len.setDecimals(1)
        self.spin_cbar_tick_len.setValue(3.5)
        self.spin_cbar_tick_len.setMaximumWidth(110)
        self.spin_cbar_tick_len.valueChanged.connect(self._schedule_render)
        grid.addWidget(self.spin_cbar_tick_len, 2, 1)

        grid.addWidget(QLabel("刻度粗细"), 2, 2)
        self.spin_cbar_tick_width = QDoubleSpinBox()
        self.spin_cbar_tick_width.setRange(0.1, 10.0)
        self.spin_cbar_tick_width.setDecimals(2)
        self.spin_cbar_tick_width.setValue(0.8)
        self.spin_cbar_tick_width.setMaximumWidth(110)
        self.spin_cbar_tick_width.valueChanged.connect(self._schedule_render)
        grid.addWidget(self.spin_cbar_tick_width, 2, 3)

        grid.addWidget(QLabel("刻度数字字号"), 3, 0)
        # 注意：这里**不能**叫 spin_cbar_label_size —— 标签窗里有同名控件，
        # 会把本对象覆盖掉，导致"数值字号"看起来调了没反应（踩过）。
        self.spin_cbar_tick_font_size = QDoubleSpinBox()
        self.spin_cbar_tick_font_size.setRange(1.0, 48.0)
        self.spin_cbar_tick_font_size.setDecimals(1)
        self.spin_cbar_tick_font_size.setValue(11.0)
        self.spin_cbar_tick_font_size.setMaximumWidth(110)
        self.spin_cbar_tick_font_size.valueChanged.connect(self._schedule_render)
        grid.addWidget(self.spin_cbar_tick_font_size, 3, 1)

        grid.addWidget(QLabel("与图间距"), 4, 0)
        self.spin_cbar_pad = QDoubleSpinBox()
        self.spin_cbar_pad.setRange(0.0, 0.40)
        self.spin_cbar_pad.setDecimals(2)
        self.spin_cbar_pad.setSingleStep(0.01)
        self.spin_cbar_pad.setValue(0.02)
        self.spin_cbar_pad.setMaximumWidth(110)
        self.spin_cbar_pad.setToolTip("颜色条与主图之间的横向距离（改完会重绘）")
        self.spin_cbar_pad.valueChanged.connect(self._schedule_render)
        grid.addWidget(self.spin_cbar_pad, 4, 1)

        grid.addWidget(QLabel("与图长度"), 4, 2)
        self.spin_cbar_shrink = QDoubleSpinBox()
        self.spin_cbar_shrink.setRange(0.0, 1.0)
        self.spin_cbar_shrink.setDecimals(2)
        self.spin_cbar_shrink.setSingleStep(0.05)
        self.spin_cbar_shrink.setValue(0.0)
        self.spin_cbar_shrink.setMaximumWidth(110)
        self.spin_cbar_shrink.setToolTip("0 = 与主图等高；0.5 = 半高；数值越小色条越短")
        self.spin_cbar_shrink.valueChanged.connect(self._schedule_render)
        grid.addWidget(self.spin_cbar_shrink, 4, 3)
        grid.addWidget(QLabel("刻度数字字体"), 3, 2)
        self.dd_cbar_font = QComboBox()
        for family in available_font_families():
            self.dd_cbar_font.addItem(family)
        self.dd_cbar_font.currentIndexChanged.connect(self._schedule_render)
        grid.addWidget(self.dd_cbar_font, 3, 3)

        grid.addWidget(QLabel("刻度方向"), 5, 0)
        self.dd_cbar_tick_dir = QComboBox()
        for _label, _value in (("向外", "out"), ("向内", "in"), ("不显示", "none")):
            self.dd_cbar_tick_dir.addItem(_label, _value)
        self.dd_cbar_tick_dir.setToolTip("颜色条刻度线的方向；选「不显示」时长设 0")
        self.dd_cbar_tick_dir.currentIndexChanged.connect(self._schedule_render)
        grid.addWidget(self.dd_cbar_tick_dir, 5, 1)

        grid.addWidget(QLabel("刻度颜色"), 5, 2)
        hb_tick_color = QHBoxLayout()
        hb_tick_color.setContentsMargins(0, 0, 0, 0)
        self.btn_cbar_tick_color = QPushButton("默认黑")
        self.btn_cbar_tick_color.setToolTip("点一下打开取色器（只改刻度线，不改数字）")
        self.btn_cbar_tick_color.clicked.connect(self._pick_cbar_tick_color)
        hb_tick_color.addWidget(self.btn_cbar_tick_color)
        self.btn_cbar_tick_color_reset = QPushButton("↺")
        self.btn_cbar_tick_color_reset.setFixedWidth(28)
        self.btn_cbar_tick_color_reset.setToolTip("恢复默认黑色刻度线")
        self.btn_cbar_tick_color_reset.clicked.connect(self._reset_cbar_tick_color)
        hb_tick_color.addWidget(self.btn_cbar_tick_color_reset)
        grid.addLayout(hb_tick_color, 5, 3)
        self._cbar_tick_color = ""

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self._colorbar_dialog.reject)
        buttons.clicked.connect(lambda _: self._colorbar_dialog.accept())
        self.btn_cbar_label = QPushButton("🏷️ 颜色条标签…")
        self.btn_cbar_label.setToolTip("设置颜色条标签的内容（支持 $…$ 上下标）、字号与显隐")
        self.btn_cbar_label.clicked.connect(lambda: self._cbar_label_dialog.exec())
        grid.addWidget(self.btn_cbar_label, 6, 0, 1, 4)

        grid.addWidget(buttons, 7, 0, 1, 4)

    # ------------------------------------------------------ 颜色条（双击弹窗）



    def _open_colorbar_dialog(self):
        """双击颜色条时打开；没有颜色条就提示一下。"""
        if getattr(self, "_colorbar", None) is None:
            self.log_ready.emit("ℹ️ 当前视图没有颜色条，先画一张带色标的图再双击。")
            return
        self._colorbar_dialog.exec()


        # region == "none"：上/右边框，什么都不做






        # 字体 / 刻度粗细 / 边框粗细已在函数开头应用（见上方注释）
    def _browse_dir(self, line_edit):
        folder = QFileDialog.getExistingDirectory(self, "Select Directory", os.getcwd())
        if folder: line_edit.setText(folder)

    def _load_params(self):
        """载入单谱模块导出的模板；模板不完整/版本不符时明确报错，绝不静默取默认值。"""
        file, _ = QFileDialog.getOpenFileName(self, "Select Parameter Config", "", "Text Files (*.txt);;All Files (*)")
        if not file:
            return

        try:
            config = DRTConfig.from_file(file)
            self.drt_config = config

            if config.peak_deconv_enabled and config.peak_tau_positions:
                count = len(config.peak_tau_positions)
                self.lbl_param_status.setText(f"Active Template: {count} Peaks Locked with Confidence Engine")
                self.lbl_param_status.setStyleSheet("color: #2E7D32; font-size: 11px; font-weight: bold;")
            else:
                self.lbl_param_status.setText(f"Active File: [{os.path.basename(file)}] (No Peak Template)")
                self.lbl_param_status.setStyleSheet("color: #D95319; font-size: 11px; font-weight: bold;")

            self.log_ready.emit(
                f"✅ 成功加载反演模板 [{os.path.basename(file)}]（Schema v{SCHEMA_VERSION}，"
                f"L0: {config.use_L0}，C0: {config.use_C0}，扩散模型: {'开' if config.use_diff else '关'}，"
                f"数据源: {config.data_used}）"
            )
        except ConfigError as exc:
            self.log_ready.emit(f"❌ 模板不可用: {exc}")
            QMessageBox.critical(self, "Template Error", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Parse Error", f"Failed to parse config file: {exc}")

    def get_active_config(self) -> DRTConfig:
        """当前生效的反演配置：优先用载入的模板，否则从单谱面板实时读取（含已锁定的峰位）。"""
        if self.drt_config is not None:
            return self.drt_config

        single_mod = None
        main_win = self.window()
        if hasattr(main_win, 'module_cache'):
            for inst in main_win.module_cache.values():
                if inst.__class__.__name__ == 'ModDrtSingle':
                    single_mod = inst
                    break

        if single_mod is not None and hasattr(single_mod, 'ctrl_panel'):
            config = single_mod.ctrl_panel.get_config()
            peaks = getattr(single_mod.data_state, 'peak_params', None)
            if peaks is not None and len(peaks) > 0:
                config = config.replace(
                    peak_deconv_enabled=True,
                    peak_tau_positions=tuple(float(np.exp(p[1])) for p in peaks),
                )
            return config

        return DRTConfig()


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
        written_files = []
        for fp in self.raw_files:
            try:
                # 统一读取层：分隔符/编码/表头映射/Z'' 符号一次性归一，再写标准三列
                eis = read_eis(fp)
                data = np.column_stack([eis.freq, np.real(eis.z_exp), np.imag(eis.z_exp)])
                if data.shape[0] > 0 and data.shape[1] >= 3:
                    base_name = os.path.splitext(os.path.basename(fp))[0]
                    new_name = f"{prefix}-{base_name}{ext}" if prefix else f"{base_name}{ext}"
                    target = os.path.join(out_dir, new_name)
                    np.savetxt(target, data, delimiter=delimiter, fmt='%.8e')
                    written_files.append(target)
                    success_count += 1
            except Exception as e:
                self.log_ready.emit(f"⚠️ 预处理跳过文件 {os.path.basename(fp)}: {str(e)}")
                continue

        # 记下本次预处理产物：批处理优先用这份"用户本次选中的文件"，
        # 而不是无条件扫描整个目录（旧运行的文件会混进来，新选的文件反而被忽略）
        self._preprocessed_files = written_files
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





        



    def _verify_project(self):
        """检查输出目录是不是一个自洽的项目（不重跑，只核对记录与产物）。"""
        from core.project import verify_project

        out_dir = self.edit_drt_dir.text().strip()
        if not out_dir:
            self.log_ready.emit("⚠️ 请先指定输出目录（DRT Output Directory）。")
            return
        try:
            report = verify_project(out_dir, config=self.get_active_config())
        except Exception as exc:
            self.log_ready.emit(f"❌ 项目验证失败: {type(exc).__name__}: {exc}")
            return
        for line in report.summary().splitlines():
            self.log_ready.emit(f"📂 {line}")

    def _cancel_batch(self):
        worker = getattr(self, "batch_worker", None) or getattr(self, "worker", None)
        if worker is None:
            return
        worker.cancel()
        self.log_ready.emit("⏹ 已请求取消，正在收尾（已完成的谱仍会写入汇总表）...")

    def _handle_batch_drt(self):
        pre_dir = self.edit_pre_dir.text()
        selected = getattr(self, "_preprocessed_files", None)
        if selected and all(os.path.isfile(path) for path in selected):
            target_files = list(selected)
        else:
            target_files = get_valid_input_eis_files(pre_dir, prefix=self.edit_pre_prefix.text())
        
        if not target_files:
            QMessageBox.warning(self, "Warning", f"No valid EIS files (starting with 'EIS') found in {pre_dir}")
            return

        out_dir = self.edit_drt_dir.text()
        prefix = self.edit_drt_prefix.text()

        # 先校验再改按钮状态：早先是"先禁用 Run、再 validate"，校验失败直接 return，
        # 结果 Run 永久禁用、Cancel 又没 worker —— 用户只能重启程序
        active_config = self.get_active_config()
        problems = active_config.validate()
        if problems:
            QMessageBox.critical(self, "Invalid Configuration",
                                 "参数校验未通过：\n• " + "\n• ".join(problems))
            return

        self.btn_run_drt.setEnabled(False)
        self.btn_cancel_drt.setEnabled(True)
        self.log_ready.emit(
            f"🚀 启动大批量自动化求解管线，识别到有效 EIS 谱图: {len(target_files)} 组"
            f"（数据源 {active_config.data_used}，L0={active_config.use_L0}，C0={active_config.use_C0}，"
            f"扩散模型={'开' if active_config.use_diff else '关'}）..."
        )

        try:
            worker = BatchDRTWorker(target_files, out_dir, prefix, active_config,
                                    workers=self.spin_jobs.value(),
                                    resume=self.cb_resume.isChecked(),
                                    view_settings=self.collect_view_settings())
            # 取消按钮读的是 batch_worker；两处引用指向同一个对象，避免再出现"属性名对不上"
            self.worker = self.batch_worker = worker
            worker.progress.connect(lambda c, t, f: self.log_ready.emit(f"[{c}/{t}] 求解并评估置信区间: {f}"))
            worker.error.connect(lambda e: self.log_ready.emit(f"Error: {e}"))
            worker.work_done.connect(self._on_batch_drt_finished)
            # 兜底：即使工作器因故没发 work_done，QThread 的结束事件也要把按钮交还给用户。
            worker.finished.connect(self._ensure_batch_button_enabled)
            worker.start()
        except Exception as exc:                    # 启动失败必须把按钮交还
            self.log_ready.emit(f"❌ 批处理启动失败: {type(exc).__name__}: {exc}")
            self.btn_run_drt.setEnabled(True)
            self.btn_cancel_drt.setEnabled(False)

    def _ensure_batch_button_enabled(self):
        self.btn_run_drt.setEnabled(True)
        self.btn_cancel_drt.setEnabled(False)

    def _on_batch_drt_finished(self, success_count, summary_path, skipped):
        """批次结束（成功或失败）的唯一回调：无论如何都要把按钮交还给用户。"""
        self.btn_run_drt.setEnabled(True)
        self.btn_cancel_drt.setEnabled(False)
        self.log_ready.emit(f"✅ 批量阻抗解卷积与分峰追踪完毕。成功输出谱图数: {success_count}")

        skipped = skipped or []
        if skipped:
            shown = "; ".join(f"{name}（{reason}）" for name, reason, *_ in skipped[:5])
            more = f" ... 另有 {len(skipped) - 5} 个" if len(skipped) > 5 else ""
            self.log_ready.emit(f"⚠️ 跳过 {len(skipped)} 个文件: {shown}{more}")

        if summary_path and os.path.isfile(summary_path) and success_count > 0:
            self.log_ready.emit(f"📊 批量汇总报告保存至: {summary_path}")
            QMessageBox.information(
                self, "Complete", 
                f"批量拟合与分峰追踪已成功完成！\n\n• 成功处理谱图数: {success_count}\n• 汇总大表保存路径:\n{summary_path}"
                + (f"\n• 跳过文件数: {len(skipped)}（详见汇总表 Skipped 页）" if skipped else "")
            )
        else:
            self.log_ready.emit("⚠️ 未生成有效汇总结果，请查看上方日志中的错误信息。")
            QMessageBox.warning(
                self, "Incomplete",
                f"批处理未正常完成。\n\n• 成功处理谱图数: {success_count}\n"
                f"• 跳过文件数: {len(skipped)}\n• 请查看平台日志中的错误信息。"
            )
