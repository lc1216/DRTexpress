# modules/drt_batch.py
import os
import threading
import re
import traceback
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import (QWidget, QCheckBox, QSpinBox, QRadioButton, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QGridLayout, QDialog, QDialogButtonBox,
                             QColorDialog)
from PyQt6.QtGui import QColor
from PyQt6.QtCore import pyqtSignal, QThread
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from core.config import SCHEMA_VERSION, ConfigError, DRTConfig
from core.io import read_eis
import logging

from style.colorbar import ColorbarStyle, apply_colorbar_style, resolve_extend
from style.labels import LabelSpec

# 颜色条**标签**的默认字体 —— 与"刻度数字字体"完全独立，互不回落
DEFAULT_LABEL_FONT = "DejaVu Sans"

_LOGGER = logging.getLogger(__name__)
from style.export import (DEFAULT_DPI, EXPORT_FORMATS, MAX_DPI, MIN_DPI,
                        describe as describe_export, export_figure)
from style.colors import (DEFAULT_CUSTOM_COLORS, bake_boundary_colors, is_custom_cmap,
                          COLORMAP_CHOICES, build_cmap, color_limits, format_color,
                          parse_color)
from style.axes import (AxisLimits, TextStyle, apply_axis_limits,
                        apply_text_and_frame, available_font_families,
                        folded_tick_positions)
from style.curves import (CURVE_STYLES, MARKER_CHOICES, CurveStyle,
                          draw_curve_with_style,
                          sequence_colors)
from core.parallel import InversionJob, invert_file, run_jobs
from core.project import write_manifest
from core.reporting import summary_row, write_session_files, write_summary_workbook
from core.resume import load_progress, merge_rows, merge_skipped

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

def get_valid_input_eis_files(dir_path: str, prefix: str = "") -> list:
    """提取预处理目录中的有效 EIS 输入谱图文件。

    `prefix`：预处理时若填了前缀，产物名是 `前缀-EIS-p-1.csv`，
    不带前缀扫描规则就再也找不到它们（界面"前缀"功能因此等于不可用）。
    """
    if not os.path.exists(dir_path):
        return []
    head = (prefix.strip().lower() + "-") if prefix.strip() else ""
    valid = []
    for f in os.listdir(dir_path):
        f_lower = f.lower()
        if not f_lower.endswith(('.csv', '.txt')):
            continue
        if f_lower.endswith(('_parameters.txt', '_drt.csv', '_summary_report.xlsx')):
            continue
        if f_lower.startswith('gcd'):
            continue
        stem = f_lower[len(head):] if head and f_lower.startswith(head) else f_lower
        if stem.startswith('eis'):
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


def build_common_grid(all_data: list, x_col: str, max_points: int = 2000):
    """把多条 (x, y) 曲线重采样到同一条公共横坐标网格上。

    每个谱的 tau 网格由自身频段决定，因此批量结果的点数与位置都不一致：
    直接逐行写入同一个二维数组会因长度不同而抛 ValueError，长度恰好相同时也
    会因网格不重合而横向错位。这里统一在 log10 空间（Tau_s / Freq_Hz 轴）
    或线性空间取并集网格，再逐条插值。

    返回 (x_mesh, grid_axis, z_matrix)；无有效曲线时返回 (None, None, None)。
    """
    log_axis = x_col in ("Tau_s", "Freq_Hz")
    prepared = []
    for xv, yv in all_data:
        xv = np.asarray(xv, dtype=float)
        yv = np.asarray(yv, dtype=float)
        if xv.size == 0 or yv.size == 0:
            continue
        axis = np.log10(xv) if log_axis else xv
        order = np.argsort(axis)
        axis, yv = axis[order], yv[order]
        keep = np.isfinite(axis) & np.isfinite(yv)
        axis, yv = axis[keep], yv[keep]
        if log_axis:
            keep = np.isfinite(axis)  # log10 对非正数会产生 nan/-inf
            axis, yv = axis[keep], yv[keep]
        uniq, first_idx = np.unique(axis, return_index=True)
        if uniq.size < 2:
            continue
        prepared.append((uniq, yv[first_idx]))

    if not prepared:
        return None, None, None

    grid = np.unique(np.concatenate([axis for axis, _ in prepared]))
    if grid.size > max_points:
        grid = np.linspace(grid[0], grid[-1], max_points)

    z_matrix = np.empty((len(prepared), grid.size), dtype=float)
    for row, (axis, yv) in enumerate(prepared):
        values = np.interp(grid, axis, yv)
        # 该谱自身 tau 范围之外没有测量数据：必须留空，绝不能用边缘值外推成假平台。
        outside = (grid < axis[0]) | (grid > axis[-1])
        values[outside] = np.nan
        z_matrix[row] = values

    x_mesh = 10.0 ** grid if log_axis else grid
    return x_mesh, grid, z_matrix


class BatchDRTWorker(QThread):
    """
    异步批处理工作流：集成物理扩散核提取与多峰误差上下界持久化。
    """
    progress = pyqtSignal(int, int, str)
    # 不要用 finished 这个名字：它会遮蔽 QThread.finished（实测使其自动发射失效）。
    # 载荷: (成功谱图数, 汇总表路径, [(文件名, 跳过原因), ...])
    work_done = pyqtSignal(int, str, list)
    error = pyqtSignal(str)

    def __init__(self, files, out_dir, prefix, config, workers: int = 1, resume: bool = False):
        super().__init__()
        self.files = files
        self.out_dir = out_dir
        self.prefix = prefix
        self.config = config
        self.workers = int(workers)   # 1 = 串行（保持既有行为）；>1 = 并发（见 core.parallel）
        self.results = []   # 每条谱的 DRTResult（内存态，供校验与下游复用）
        self.resume = bool(resume)    # True = 跳过已有汇总表里已完成的谱，只补做剩下的
        self._cancel_event = threading.Event()

    def cancel(self):
        """请求取消批处理。

        协作式：**已提交的作业会跑完**（正在计算的那次反演无法中途打断），
        未开始的不再提交，并以"已取消（未处理）"记入跳过清单；已完成的谱照常产出汇总表。
        """
        self._cancel_event.set()

    def run(self):
        success_count = 0
        summary_path = ""
        skipped = []  # [(文件名, 跳过原因)]，供 UI 与汇总大表追溯
        try:
            if not os.path.exists(self.out_dir):
                os.makedirs(self.out_dir)

            total = len(self.files)
            summary_records = []
            resumed_rows, resumed_skipped = [], []

            if self.resume:
                def _csv_path(filename):
                    stem = os.path.splitext(filename)[0]
                    name = (f"{self.prefix}-{stem}.csv" if self.prefix else f"{stem}_DRT.csv")
                    return os.path.join(self.out_dir, name)

                state = load_progress(self.out_dir, self.config, csv_resolver=_csv_path)
                if state.usable:
                    resumed_rows = list(state.done_files.values())
                    resumed_skipped = list(state.skipped)
                    done_names = set(state.done_files)
                    pending = [(position, path) for position, path in enumerate(self.files, start=1)
                               if os.path.basename(path) not in done_names]
                    skipped.extend(resumed_skipped)
                    self.error.emit(
                        f"⏩ 断点续跑：{state.reason}；本次处理 {len(pending)} 个"
                    )
                    if not pending:
                        self.error.emit("⏩ 没有需要补做的谱，直接重建汇总表")
                else:
                    self.error.emit(f"⏩ 无法续跑（{state.reason}），按整批处理")
                    pending = list(enumerate(self.files, start=1))
            else:
                pending = list(enumerate(self.files, start=1))

            jobs = [InversionJob(index=position, path=path, config=self.config)
                    for position, path in pending]
            if self.workers > 1:
                self.error.emit(f"🚀 并发批处理：{self.workers} 路（进程池优先，受限环境自动退回线程池）")

            def _report_progress(done, count):
                position = min(max(done, 1), count) - 1
                path = pending[position][1] if position < len(pending) else None
                self.progress.emit(done, count, os.path.basename(path) if path else "")

            outcomes = run_jobs(
                jobs, invert_file, workers=self.workers,
                progress=_report_progress, warn=self.error.emit,
                should_stop=self._cancel_event,
            )
            cancelled_count = sum(1 for outcome in outcomes if getattr(outcome, "cancelled", False))
            if cancelled_count:
                self.error.emit(
                    f"⏹ 已取消：本批共 {len(outcomes)} 个文件，"
                    f"未处理 {cancelled_count} 个（已完成的谱仍会写入汇总表）"
                )

            for outcome in outcomes:
                filename = outcome.filename
                for note in outcome.notes:
                    self.error.emit(f"ℹ️ {filename}: {note}")
                if not outcome.ok:
                    skipped.append((filename, outcome.reason))
                    self.error.emit(f"文件 {filename} 跳过: {outcome.reason}")
                    continue

                try:
                    # 与单谱模块完全相同的唯一引擎（此处只做落盘与汇总）
                    result = outcome.result

                    name_no_ext = os.path.splitext(filename)[0]
                    save_name = f"{self.prefix}-{name_no_ext}.csv" if self.prefix else f"{name_no_ext}_DRT.csv"
                    save_path = os.path.join(self.out_dir, save_name)

                    pd.DataFrame({
                        'Freq_Hz': 1.0 / (2.0 * np.pi * result.tau),
                        'Tau_s': result.tau,
                        'Log_Tau': np.log10(result.tau),
                        'Gamma_Ohm': result.gamma
                    }).to_csv(save_path, index=False, float_format='%.8e')

                    # 汇总行由 core.reporting 统一构造：GUI 与命令行输出逐列一致
                    summary_records.append(summary_row(result, filename, outcome.index,
                                               area_cm2=self.config.area_cm2))
                    if summary_records[-1].get("Quality_Flags"):
                        self.error.emit(
                            f"⚠️ {filename} 质量提示: {summary_records[-1]['Quality_Flags']}"
                        )
                    self.results.append(result)
                    success_count += 1

                except Exception as file_error:
                    skipped.append((filename, f"处理失败: {file_error}"))
                    self.error.emit(f"文件 {filename} 处理失败: {str(file_error)}")
                    continue

            summary_path = os.path.join(self.out_dir, "Batch_DRT_Summary_Report.xlsx")
            completed_names = [row.get("Filename", "") for row in summary_records]
            summary_records = merge_rows(resumed_rows, summary_records)
            skipped = merge_skipped(resumed_skipped, skipped, completed=completed_names)
            written = write_summary_workbook(summary_records, skipped, summary_path)
            if not written:
                summary_path = ""
            # 会话记录：时间 / git 提交 / 环境 / 本次生效的配置（可被程序读回）
            write_session_files(
                self.out_dir, self.config,
                outputs=[summary_path] if summary_path else [],
            )
            # 项目清单：让这个目录可验证、可重跑、可对比
            write_manifest(
                self.out_dir, self.config, self.files, summary_path=summary_path,
                ok_count=len(summary_records), skipped=skipped,
                curve_paths=[os.path.join(self.out_dir, name) for name in
                             sorted(os.listdir(self.out_dir))
                             if name.endswith("_DRT.csv") or name.endswith(".csv")],
            )

        except Exception as e:
            self.error.emit(f"流水线终止错误: {str(e)}")
        finally:
            # 唯一完成出口：无论成功、失败还是中途 return，都必须发一次。
            # 否则调用方永远收不到通知，批处理按钮就再也回不来了。
            self.work_done.emit(success_count, summary_path, skipped)


class ModDrtBatch(QWidget):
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
        self.dd_render_style.currentTextChanged.connect(self._render_current_view)
        
        self.dd_cmap = QComboBox()
        # 色阶目录集中在 style/colors.py（原来写死在这里）
        for label, key in COLORMAP_CHOICES:
            self.dd_cmap.addItem(label, key)
        self.dd_cmap.currentIndexChanged.connect(self._render_current_view)
        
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
        self.cb_reverse_cmap.stateChanged.connect(self._render_current_view)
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
        self.cb_y_offset.stateChanged.connect(self._render_current_view)

        self.spin_y_offset = QDoubleSpinBox()
        self.spin_y_offset.setRange(0.0, 1e6); self.spin_y_offset.setDecimals(1)
        self.spin_y_offset.setValue(200.0); self.spin_y_offset.setSingleStep(25.0)
        self.spin_y_offset.setMaximumWidth(90)
        self.spin_y_offset.setToolTip("相邻谱的纵向间隔 Δ（Ω）")
        self.spin_y_offset.valueChanged.connect(self._render_current_view)

        self.cb_equal_aspect = QCheckBox("等比例坐标 (Equal aspect)")
        self.cb_equal_aspect.setChecked(True)
        self.cb_equal_aspect.setToolTip(
            "勾选后横纵轴按同一物理比例绘制（Nyquist 弧不会被竖向拉长）；"
            "取消勾选则用下面的 Ratio (H:W) 决定画框形状。"
        )
        self.cb_equal_aspect.stateChanged.connect(self._render_current_view)
        plot_grid.addWidget(self.cb_equal_aspect, 2, 0, 1, 2)

        # ---- 色标范围与"超出范围的颜色"（逻辑在 style/colors.py） ----
        self.cb_cbar_manual = QCheckBox("手动色标范围")
        self.cb_cbar_manual.setToolTip(
            "勾选后按下面的最小/最大值定色标；超出范围的值用边界颜色渲染"
            "（高于最大值 = 最大值颜色，低于最小值 = 最小值颜色），这是默认行为。")
        self.cb_cbar_manual.stateChanged.connect(self._render_current_view)
        plot_grid.addWidget(self.cb_cbar_manual, 3, 0)

        hb_cbar = QHBoxLayout()
        self.spin_cbar_min = QDoubleSpinBox(); self.spin_cbar_min.setRange(-1e9, 1e9)
        self.spin_cbar_min.setDecimals(2); self.spin_cbar_min.setValue(0.0)
        self.spin_cbar_min.setMaximumWidth(90)
        self.spin_cbar_max = QDoubleSpinBox(); self.spin_cbar_max.setRange(-1e9, 1e9)
        self.spin_cbar_max.setDecimals(2); self.spin_cbar_max.setValue(20.0)
        self.spin_cbar_max.setMaximumWidth(90)
        self.spin_cbar_min.valueChanged.connect(self._render_current_view)
        self.spin_cbar_max.valueChanged.connect(self._render_current_view)
        hb_cbar.addWidget(QLabel("min"))
        hb_cbar.addWidget(self.spin_cbar_min)
        hb_cbar.addWidget(QLabel("max"))
        hb_cbar.addWidget(self.spin_cbar_max)
        plot_grid.addLayout(hb_cbar, 3, 1, 1, 3)

        self.edit_under = QLineEdit()
        self.edit_under.setPlaceholderText("低于下限的颜色（HEX / R,G,B，空=色阶首色）")
        self.edit_under.editingFinished.connect(self._render_current_view)
        btn_pick_under = QPushButton("🎨"); btn_pick_under.setMaximumWidth(34)
        btn_pick_under.setToolTip("用取色器选择低于范围的颜色")
        btn_pick_under.clicked.connect(lambda: self._pick_color(self.edit_under))

        self.edit_over = QLineEdit()
        self.edit_over.setPlaceholderText("高于上限的颜色（HEX / R,G,B，空=色阶末色）")
        self.edit_over.editingFinished.connect(self._render_current_view)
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
        self.dd_curve_style.currentIndexChanged.connect(self._render_current_view)

        # 网格：热图默认不画虚线网格（用户要求），需要时可在这里打开
        self.cb_show_grid = QCheckBox("显示虚线网格 (Grid)")
        self.cb_show_grid.setChecked(False)
        self.cb_show_grid.setToolTip(
            "默认关闭：2D 热图上的虚线网格会盖住色块。需要时可勾选。")
        self.cb_show_grid.stateChanged.connect(self._render_current_view)
        plot_grid.addWidget(self.cb_show_grid, 6, 0, 1, 4)

        plot_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        plot_buttons.rejected.connect(self._plot_settings_dialog.reject)
        plot_buttons.clicked.connect(lambda _: self._plot_settings_dialog.accept())
        # 注意：Close 必须在**另一行**（第 7 行）。之前它和网格开关同在 (6,0,1,4)，
        # 按钮叠在勾选框上，导致"显示虚线网格"根本点不到。
        plot_grid.addWidget(plot_buttons, 7, 0, 1, 4)

        # 第一行的按钮：点开就是刚才那些设置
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
        self.spin_line_width.valueChanged.connect(self._render_current_view)
        curve_grid.addWidget(self.spin_line_width, 2, 1)

        curve_grid.addWidget(QLabel("线型"), 2, 2)
        self.dd_line_style = QComboBox()
        for label, value in (("实线", "-"), ("虚线", "--"), ("点线", ":"), ("点划线", "-.")):
            self.dd_line_style.addItem(label, value)
        self.dd_line_style.currentIndexChanged.connect(self._render_current_view)
        curve_grid.addWidget(self.dd_line_style, 2, 3)

        curve_grid.addWidget(QLabel("透明度"), 3, 0)
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.05, 1.0); self.spin_alpha.setDecimals(2)
        self.spin_alpha.setSingleStep(0.05); self.spin_alpha.setValue(0.85)
        self.spin_alpha.setMaximumWidth(90)
        self.spin_alpha.valueChanged.connect(self._render_current_view)
        curve_grid.addWidget(self.spin_alpha, 3, 1)

        # 点：形状（含"球体（近似）"）/ 大小 / 边宽 —— 与线分开控制
        curve_grid.addWidget(QLabel("标记形状"), 3, 2)
        self.dd_marker_shape = QComboBox()
        for label, _ in MARKER_CHOICES:
            self.dd_marker_shape.addItem(label)
        self.dd_marker_shape.currentIndexChanged.connect(self._render_current_view)
        curve_grid.addWidget(self.dd_marker_shape, 3, 3)

        curve_grid.addWidget(QLabel("标记大小"), 4, 0)
        self.spin_marker_size = QDoubleSpinBox()
        self.spin_marker_size.setRange(0.0, 40.0); self.spin_marker_size.setDecimals(1)
        self.spin_marker_size.setSingleStep(0.5); self.spin_marker_size.setValue(2.4)
        self.spin_marker_size.setMaximumWidth(90)
        self.spin_marker_size.valueChanged.connect(self._render_current_view)
        curve_grid.addWidget(self.spin_marker_size, 4, 1)

        curve_grid.addWidget(QLabel("标记边宽"), 4, 2)
        self.spin_marker_edge = QDoubleSpinBox()
        self.spin_marker_edge.setRange(0.0, 10.0); self.spin_marker_edge.setDecimals(2)
        self.spin_marker_edge.setSingleStep(0.1); self.spin_marker_edge.setValue(0.0)
        self.spin_marker_edge.setMaximumWidth(90)
        self.spin_marker_edge.valueChanged.connect(self._render_current_view)
        curve_grid.addWidget(self.spin_marker_edge, 4, 3)

        curve_grid.addWidget(QLabel("<b>Curve Style</b>"), 5, 0)
        curve_grid.addWidget(self.dd_curve_style, 5, 1, 1, 3)
        self.dd_curve_style.currentIndexChanged.connect(self._apply_curve_preset)

        self.cb_marker_edge = QCheckBox("标记有边")
        self.cb_marker_edge.setChecked(True)
        self.cb_marker_edge.setToolTip("取消勾选后标记不描边（球体近似也会去掉暗边）")
        self.cb_marker_edge.stateChanged.connect(self._render_current_view)
        curve_grid.addWidget(self.cb_marker_edge, 6, 0, 1, 2)

        curve_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        curve_buttons.rejected.connect(self._curve_dialog.reject)
        curve_buttons.clicked.connect(lambda _: self._curve_dialog.accept())
        # 行号不重叠（Close 从第 6 行下移到第 7 行）
        curve_grid.addWidget(curve_buttons, 7, 0, 1, 4)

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
            box.valueChanged.connect(self._render_current_view)
            return box

        # ---- X 轴 ----
        self._x_axis_dialog, xg, xb = _make_dialog("X Axis")
        self.cb_axis_x_manual = QCheckBox("手动 X 范围")
        self.cb_axis_x_manual.stateChanged.connect(self._render_current_view)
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
        self.cb_axis_x_log10.stateChanged.connect(self._render_current_view)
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
        self.cb_show_xtick_labels.stateChanged.connect(self._render_current_view)
        xg.addWidget(self.cb_show_xtick_labels, 4, 2, 1, 2)
        self.cb_x_label_bold = QCheckBox("横轴标签加粗")
        self.cb_x_label_bold.setChecked(True)
        self.cb_x_label_bold.setToolTip("只影响横轴标签（X/Y 可分别设置）")
        self.cb_x_label_bold.stateChanged.connect(self._render_current_view)
        xg.addWidget(self.cb_x_label_bold, 5, 0, 1, 2)
        xg.addWidget(xb, 6, 0, 1, 4)

        # ---- Y 轴 ----
        self._y_axis_dialog, yg, yb = _make_dialog("Y Axis")
        self.cb_axis_y_manual = QCheckBox("手动 Y 范围")
        self.cb_axis_y_manual.stateChanged.connect(self._render_current_view)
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
        self.cb_axis_voltage.stateChanged.connect(self._render_current_view)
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
        self.cb_show_ytick_labels.stateChanged.connect(self._render_current_view)
        yg.addWidget(self.cb_show_ytick_labels, 6, 2, 1, 2)
        yg.addWidget(QLabel("Y 刻度线"), 7, 0)
        self.dd_y_tick_dir = QComboBox()
        for _label, _value in (("向外", "out"), ("向内", "in"), ("不显示", "none")):
            self.dd_y_tick_dir.addItem(_label, _value)
        self.dd_y_tick_dir.setToolTip("纵轴刻度线的方向；选「不显示」时长设 0")
        self.dd_y_tick_dir.currentIndexChanged.connect(self._render_current_view)
        yg.addWidget(self.dd_y_tick_dir, 7, 1)
        self.cb_y_label_bold = QCheckBox("纵轴标签加粗")
        self.cb_y_label_bold.setChecked(True)
        self.cb_y_label_bold.setToolTip("只影响纵轴标签（X/Y 可分别设置）")
        self.cb_y_label_bold.stateChanged.connect(self._render_current_view)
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
        self.dd_font_family.currentIndexChanged.connect(self._render_current_view)
        rg.addWidget(self.dd_font_family, 2, 1)
        rg.addWidget(QLabel("字号"), 2, 2)
        self.spin_font_size = _spin(1.0, 48.0, 11.0, decimals=1, width=90)
        rg.addWidget(self.spin_font_size, 2, 3)
        self.cb_show_title = QCheckBox("显示标题")
        self.cb_show_title.setChecked(True)
        self.cb_show_title.stateChanged.connect(self._render_current_view)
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
            size.valueChanged.connect(self._render_current_view)
            grid.addWidget(QLabel("字号"), 1, 0)
            grid.addWidget(size, 1, 1)

            visible = QCheckBox("显示")
            visible.setChecked(True)
            visible.stateChanged.connect(self._render_current_view)
            grid.addWidget(visible, 1, 2, 1, 2)

            # 字体种类：X / Y 标签各自独立
            family = QComboBox()
            for name in available_font_families():
                family.addItem(name)
            family.currentIndexChanged.connect(self._render_current_view)
            grid.addWidget(QLabel("字体"), 2, 0)
            grid.addWidget(family, 2, 1, 1, 3)

            hint = QLabel("支持 mathtext：下标 $H_2O$、上标 $x^{2}$、希腊字母 $\\tau$")
            hint.setStyleSheet("color: #666;")
            grid.addWidget(hint, 3, 0, 1, 4)

            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(dialog.reject)
            buttons.clicked.connect(lambda _: dialog.accept())
            grid.addWidget(buttons, 4, 0, 1, 4)
            edit.editingFinished.connect(self._render_current_view)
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

    def _axis_limits(self):
        """按控件状态构造坐标范围。

        X 与 Y **各自有手动开关**（拆窗后不再共用一个勾选框）：
        只勾 X 就只固定 X，Y 保持自动。
        """
        manual_x = (self.cb_axis_x_manual.isChecked()
                    if hasattr(self, "cb_axis_x_manual") else False)
        manual_y = (self.cb_axis_y_manual.isChecked()
                    if hasattr(self, "cb_axis_y_manual") else False)
        if not manual_x and not manual_y:
            return None
        return AxisLimits(
            x_min=float(self.spin_axis_x_min.value()) if manual_x else None,
            x_max=float(self.spin_axis_x_max.value()) if manual_x else None,
            y_min=float(self.spin_axis_y_min.value()) if manual_y else None,
            y_max=float(self.spin_axis_y_max.value()) if manual_y else None,
            log10_x=self.cb_axis_x_log10.isChecked(), log10_y=False,
            use_voltage_y=getattr(self, "cb_axis_voltage", None) is not None
            and self.cb_axis_voltage.isChecked(),
            voltage_start=float(self.spin_v_start.value()) if hasattr(self, "spin_v_start") else 1.5,
            voltage_end=float(self.spin_v_end.value()) if hasattr(self, "spin_v_end") else 4.3,
            voltage_back=float(self.spin_v_back.value()) if hasattr(self, "spin_v_back") else 1.5,
        )

    def _label_spec(self, which: str) -> LabelSpec:
        """X / Y 轴标签的设置（内容留空 = 沿用自动标签）。"""
        prefix = "x" if str(which).lower() == "x" else "y"
        edit = getattr(self, f"edit_{prefix}label", None)
        size = getattr(self, f"spin_{prefix}label_size", None)
        visible = getattr(self, f"cb_show_{prefix}label", None)
        text = edit.text().strip() if edit is not None else ""
        family = getattr(self, f"dd_{prefix}label_font", None)
        return LabelSpec(
            text=text if text else None,
            size=float(size.value()) if size is not None else None,
            visible=bool(visible.isChecked()) if visible is not None else True,
            family=family.currentText() if family is not None else None,
        )

    def _cbar_label_spec(self) -> LabelSpec:
        edit = getattr(self, "edit_cbar_label", None)
        size = getattr(self, "spin_cbar_label_size", None)
        visible = getattr(self, "cb_show_cbar_label", None)
        family = getattr(self, "dd_cbar_label_font", None)
        text = edit.text().strip() if edit is not None else ""
        return LabelSpec(
            text=text if text else None,
            size=float(size.value()) if size is not None else None,
            visible=bool(visible.isChecked()) if visible is not None else True,
            family=family.currentText() if family is not None else None,
        )

    def _text_style(self) -> TextStyle:
        """字体/刻度/边框外观；控件缺失时退回默认值。"""
        family = (self.dd_font_family.currentText()
                  if getattr(self, "dd_font_family", None) is not None else None)
        return TextStyle(
            family=family or "DejaVu Sans",
            size=float(self.spin_font_size.value()) if hasattr(self, "spin_font_size") else 11.0,
            tick_width_x=float(self.spin_tick_width_x.value()) if hasattr(self, "spin_tick_width_x") else 0.8,
            tick_width_y=float(self.spin_tick_width_y.value()) if hasattr(self, "spin_tick_width_y") else 0.8,
            spine_width=float(self.spin_spine_width.value()) if hasattr(self, "spin_spine_width") else 1.0,
            tick_length_x=(float(self.spin_tick_len_x.value())
                           if hasattr(self, "spin_tick_len_x") else 3.5),
            tick_length_y=(float(self.spin_tick_len_y.value())
                           if hasattr(self, "spin_tick_len_y") else 3.5),
            show_title=(self.cb_show_title.isChecked() if hasattr(self, "cb_show_title") else True),
            show_x_label=self._label_spec("x").visible,
            show_y_label=self._label_spec("y").visible,
            show_tick_labels_x=(self.cb_show_xtick_labels.isChecked()
                                if hasattr(self, "cb_show_xtick_labels") else True),
            show_tick_labels_y=(self.cb_show_ytick_labels.isChecked()
                                if hasattr(self, "cb_show_ytick_labels") else True),
            y_tick_direction=((self.dd_y_tick_dir.currentData() or "out")
                              if hasattr(self, "dd_y_tick_dir") else "out"),
            x_label_bold=(self.cb_x_label_bold.isChecked()
                          if hasattr(self, "cb_x_label_bold") else True),
            y_label_bold=(self.cb_y_label_bold.isChecked()
                          if hasattr(self, "cb_y_label_bold") else True),
            **self._label_style_kwargs(),
        )

    def _label_style_kwargs(self) -> dict:
        """只摊开"内容/字号"两类字段；显隐已在上面的 show_x_label/show_y_label 处理。

        （踩过：这里若也返回 show_x_label，会和显式关键字重复 ——
        `TypeError: got multiple values for keyword argument 'show_x_label'`。）
        """
        kwargs = {}
        for which in ("x", "y"):
            spec = self._label_spec(which)
            kwargs[f"{which}_label_text"] = spec.text
            kwargs[f"{which}_label_size"] = spec.size
            kwargs[f"{which}_label_family"] = spec.family
        return kwargs

    def _voltage_axis(self):
        """纵轴是否用电压、以及 初/末/回 三个电位。与"手动坐标范围"开关**无关**。

        （踩过：第一版把电压设置塞进 `_axis_limits()`，而该函数在自动模式下返回 None，
        于是勾了"纵轴用电压"也没反应。）
        """
        if getattr(self, "cb_axis_voltage", None) is None:
            return False, 1.5, 4.3, 1.5
        return (self.cb_axis_voltage.isChecked(),
                float(self.spin_v_start.value()),
                float(self.spin_v_end.value()),
                float(self.spin_v_back.value()))

    def _refresh_axis_button(self, *_):
        limits = self._axis_limits()
        parts = []
        if limits is not None:
            parts.append(limits.describe())
        else:
            parts.append("auto")
        enabled, v_start, v_end, v_back = self._voltage_axis()
        if enabled:
            parts.append(f"V {v_start:g}→{v_end:g}→{v_back:g}")
        self.btn_axis_range.setText("📐 Axes: " + " | ".join(parts))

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

    def _refresh_plot_settings_button(self, *_):
        """按钮上摘要当前的非默认设置，免得每次都要点开看。"""
        bits = []
        if getattr(self, "cb_y_offset", None) is not None and self.cb_y_offset.isChecked():
            bits.append(f"Δ={self.spin_y_offset.value():g}")
        if getattr(self, "cb_equal_aspect", None) is not None and not self.cb_equal_aspect.isChecked():
            bits.append("free aspect")
        if getattr(self, "cb_cbar_manual", None) is not None and self.cb_cbar_manual.isChecked():
            bits.append(f"{self.spin_cbar_min.value():g}~{self.spin_cbar_max.value():g}")
        if getattr(self, "edit_under", None) is not None and (
                self.edit_under.text().strip() or self.edit_over.text().strip()):
            bits.append("custom colors")
        if getattr(self, "dd_curve_style", None) is not None:
            bits.append(self.dd_curve_style.currentText().split(" (")[0])
        self.btn_plot_settings.setText("⚙️ Plot: " + ", ".join(bits) if bits else "⚙️ Plot Settings")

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

    def _cmap_reverse(self) -> bool:
        """反转配色开关；自定义渐变时恒为 False（对它无意义）。"""
        if self._custom_cmap_selected():
            return False
        box = getattr(self, "cb_reverse_cmap", None)
        return bool(box is not None and box.isChecked())

    def _pick_custom_color(self, slot: int):
        """取色器：把第 slot 个渐变色写进状态与按钮。"""
        current = parse_color(self._custom_colors[slot]) or (0.0, 0.0, 0.0, 1.0)
        chosen = QColorDialog.getColor(QColor.fromRgbF(*current), self, "选择渐变色")
        if chosen.isValid():
            self._custom_colors[slot] = format_color(chosen.getRgbF())
            self._refresh_custom_color_buttons()
            self._render_current_view()

    def _refresh_custom_color_buttons(self, *_):
        """刷新取色按钮外观与可用性；同时按是否自定义来启用/禁用反转开关。"""
        if not getattr(self, "btn_custom_colors", None):
            return
        active = self._custom_cmap_selected()
        if getattr(self, "cb_reverse_cmap", None) is not None:
            # 自定义渐变忽略反转，干脆禁用并提示，避免"勾了没反应"
            self.cb_reverse_cmap.setEnabled(not active)
        three = getattr(self, "_custom_mode", "two") == "three"
        for slot, button in enumerate(self.btn_custom_colors):
            enabled = active and (slot < 2 or three)
            button.setEnabled(enabled)
            rgba = parse_color(self._custom_colors[slot])
            if rgba is not None:
                r, g, b = (int(round(255 * value)) for value in rgba[:3])
                button.setStyleSheet(
                    f"background-color: rgb({r},{g},{b}); border: 1px solid #444;")
        if getattr(self, "label_custom_hint", None) is not None:
            self.label_custom_hint.setVisible(not active)
            if active:
                mode = "三色" if three else "双色"
                self.label_custom_hint.setText(f"（当前：{mode}渐变）")

    def _custom_colors_arg(self):
        """给 build_cmap / sequence_colors 的颜色参数（非自定义模式返回 None）。

        双色模式只给 2 个颜色（两端），三色模式给 3 个（起点/中间/终点）。
        """
        if not self._custom_cmap_selected():
            return None
        if getattr(self, "_custom_mode", "two") == "two":
            return [self._custom_colors[0], self._custom_colors[1]]
        return list(self._custom_colors)

    def _color_limits_for(self, values):
        """按控件状态算本次绘图的色标配置（范围 + 越界颜色 + extend）。"""
        vmin = vmax = None
        if getattr(self, "cb_cbar_manual", None) is not None and self.cb_cbar_manual.isChecked():
            vmin = float(self.spin_cbar_min.value())
            vmax = float(self.spin_cbar_max.value())
        return color_limits(
            values, self.dd_cmap.currentData(), vmin=vmin, vmax=vmax,
            under=self.edit_under.text() if hasattr(self, "edit_under") else None,
            over=self.edit_over.text() if hasattr(self, "edit_over") else None,
            # 自定义渐变（双色/三色）的颜色必须从这里传下去，
            # 否则 2D 热图用的还是内置色阶（用户报告过"二维颜色没被应用"）
            colors=self._custom_colors_arg(),
            reverse=self._cmap_reverse(),
        )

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
        self.cb_cbar_flat.stateChanged.connect(self._render_current_view)
        grid.addWidget(self.cb_cbar_flat, 0, 0, 1, 4)

        grid.addWidget(QLabel("刻度间隔"), 1, 0)
        self.spin_cbar_tick_step = QDoubleSpinBox()
        self.spin_cbar_tick_step.setRange(0.0, 1e9)
        self.spin_cbar_tick_step.setDecimals(3)
        self.spin_cbar_tick_step.setValue(0.0)
        self.spin_cbar_tick_step.setMaximumWidth(110)
        self.spin_cbar_tick_step.setToolTip("0 = 自动；例如填 50 就得到 0、50、100 …")
        self.spin_cbar_tick_step.valueChanged.connect(self._render_current_view)
        grid.addWidget(self.spin_cbar_tick_step, 1, 1)
        grid.addWidget(QLabel("（0 = 自动）"), 1, 2, 1, 2)

        grid.addWidget(QLabel("刻度长度"), 2, 0)
        self.spin_cbar_tick_len = QDoubleSpinBox()
        self.spin_cbar_tick_len.setRange(0.0, 30.0)
        self.spin_cbar_tick_len.setDecimals(1)
        self.spin_cbar_tick_len.setValue(3.5)
        self.spin_cbar_tick_len.setMaximumWidth(110)
        self.spin_cbar_tick_len.valueChanged.connect(self._render_current_view)
        grid.addWidget(self.spin_cbar_tick_len, 2, 1)

        grid.addWidget(QLabel("刻度粗细"), 2, 2)
        self.spin_cbar_tick_width = QDoubleSpinBox()
        self.spin_cbar_tick_width.setRange(0.1, 10.0)
        self.spin_cbar_tick_width.setDecimals(2)
        self.spin_cbar_tick_width.setValue(0.8)
        self.spin_cbar_tick_width.setMaximumWidth(110)
        self.spin_cbar_tick_width.valueChanged.connect(self._render_current_view)
        grid.addWidget(self.spin_cbar_tick_width, 2, 3)

        grid.addWidget(QLabel("刻度数字字号"), 3, 0)
        # 注意：这里**不能**叫 spin_cbar_label_size —— 标签窗里有同名控件，
        # 会把本对象覆盖掉，导致"数值字号"看起来调了没反应（踩过）。
        self.spin_cbar_tick_font_size = QDoubleSpinBox()
        self.spin_cbar_tick_font_size.setRange(1.0, 48.0)
        self.spin_cbar_tick_font_size.setDecimals(1)
        self.spin_cbar_tick_font_size.setValue(11.0)
        self.spin_cbar_tick_font_size.setMaximumWidth(110)
        self.spin_cbar_tick_font_size.valueChanged.connect(self._render_current_view)
        grid.addWidget(self.spin_cbar_tick_font_size, 3, 1)

        grid.addWidget(QLabel("与图间距"), 4, 0)
        self.spin_cbar_pad = QDoubleSpinBox()
        self.spin_cbar_pad.setRange(0.0, 0.40)
        self.spin_cbar_pad.setDecimals(2)
        self.spin_cbar_pad.setSingleStep(0.01)
        self.spin_cbar_pad.setValue(0.02)
        self.spin_cbar_pad.setMaximumWidth(110)
        self.spin_cbar_pad.setToolTip("颜色条与主图之间的横向距离（改完会重绘）")
        self.spin_cbar_pad.valueChanged.connect(self._render_current_view)
        grid.addWidget(self.spin_cbar_pad, 4, 1)

        grid.addWidget(QLabel("与图长度"), 4, 2)
        self.spin_cbar_shrink = QDoubleSpinBox()
        self.spin_cbar_shrink.setRange(0.0, 1.0)
        self.spin_cbar_shrink.setDecimals(2)
        self.spin_cbar_shrink.setSingleStep(0.05)
        self.spin_cbar_shrink.setValue(0.0)
        self.spin_cbar_shrink.setMaximumWidth(110)
        self.spin_cbar_shrink.setToolTip("0 = 与主图等高；0.5 = 半高；数值越小色条越短")
        self.spin_cbar_shrink.valueChanged.connect(self._render_current_view)
        grid.addWidget(self.spin_cbar_shrink, 4, 3)
        grid.addWidget(QLabel("刻度数字字体"), 3, 2)
        self.dd_cbar_font = QComboBox()
        for family in available_font_families():
            self.dd_cbar_font.addItem(family)
        self.dd_cbar_font.currentIndexChanged.connect(self._render_current_view)
        grid.addWidget(self.dd_cbar_font, 3, 3)

        grid.addWidget(QLabel("刻度方向"), 5, 0)
        self.dd_cbar_tick_dir = QComboBox()
        for _label, _value in (("向外", "out"), ("向内", "in"), ("不显示", "none")):
            self.dd_cbar_tick_dir.addItem(_label, _value)
        self.dd_cbar_tick_dir.setToolTip("颜色条刻度线的方向；选「不显示」时长设 0")
        self.dd_cbar_tick_dir.currentIndexChanged.connect(self._render_current_view)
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
    def _colorbar_style(self) -> ColorbarStyle:
        """按控件状态构造颜色条样式；控件缺失时退回默认值。"""
        def _value(widget_name, fallback):
            widget = getattr(self, widget_name, None)
            return float(widget.value()) if widget is not None else fallback

        family = (self.dd_cbar_font.currentText()
                  if getattr(self, "dd_cbar_font", None) is not None else "DejaVu Sans")
        return ColorbarStyle(
            flat_ends=(self.cb_cbar_flat.isChecked()
                       if hasattr(self, "cb_cbar_flat") else False),
            tick_step=_value("spin_cbar_tick_step", 0.0),
            tick_length=_value("spin_cbar_tick_len", 3.5),
            tick_width=_value("spin_cbar_tick_width", 0.8),
            # 刻度数字字号（§54 的"刻度数字字号"控件）
            tick_font_size=_value("spin_cbar_tick_font_size", 11.0),
            # 刻度数字字体：只由颜色条窗的下拉决定
            tick_font_family=family or "DejaVu Sans",
            # 轴标签：字号/字体/内容/显隐都只来自标签窗（**不**回落到刻度字体）
            label_size=(self._cbar_label_spec().size or 11.0),
            label_family=(self._cbar_label_spec().family or DEFAULT_LABEL_FONT),
            label_text=self._cbar_label_spec().text,
            label_visible=self._cbar_label_spec().visible,
            pad=_value("spin_cbar_pad", 0.02),
            shrink=_value("spin_cbar_shrink", 0.0),
            tick_direction=((self.dd_cbar_tick_dir.currentData() or "out")
                            if hasattr(self, "dd_cbar_tick_dir") else "out"),
            tick_color=(getattr(self, "_cbar_tick_color", "") or ""),
        )

    def _create_colorbar(self, mappable, extend=None, label=None):
        """统一的颜色条创建入口：先给默认标签，再套"间距/外观/自定义标签"。

        **顺序很关键**：`cbar.set_label()` 会覆盖 `apply_colorbar_style()` 里设的文本。
        早先是"先套样式、后设默认标签"，于是用户在标签窗里填的内容被默认值顶掉
        （表现为"颜色条标签没有显示"）。
        """
        style = self._colorbar_style()
        # 用 **cax=** 自建轴，而不是 ax= + pad/fraction：
        # `ax=` 方式下每次 `canvas.draw()` 都会把色条位置重置（实测），
        # 导致"色条不跟图调整"。cax 一旦创建就由我们摆布，draw 不会动它。
        main = self.ax.get_position()
        provisional = [main.x1 + style.pad, main.y0, style.fraction, main.height]
        cax = self.fig.add_axes(provisional)
        cbar = self.fig.colorbar(
            mappable, cax=cax,
            extend=resolve_extend(extend if extend is not None
                                  else self._color_limits_for([0.0, 1.0]).extend,
                                  style.flat_ends))
        if label:
            cbar.set_label(label, fontweight='bold')     # 默认标签先设
        apply_colorbar_style(cbar, style)                # 自定义标签/字号/显隐后设
        self._colorbar = cbar
        return cbar

    def _center_plot_group(self):
        """让颜色条**纵向对齐主图**，并把"主图 + 色条"整体水平居中。

        两个坑：
        1. `Ratio(H:W)` 是通过 `set_box_aspect` 在**绘制时**才收缩主图的，
           而色条是按收缩**之前**的框定位的 —— 于是图变高变矮后色条对不上
           （用户报"颜色bar没有根据图调整"）。这里先手动 `apply_aspect()` 取到
           实际框，再按它摆放色条。
        2. `fig.colorbar(ax=…)` 会在右侧占位，而各风格 `subplots_adjust` 左右边距不等，
           整组会偏右 —— 平移两者使合起来的中点落在画布中线。
        """
        if getattr(self, "_colorbar", None) is None:
            return
        try:
            main = self.ax.get_position()
            bar = self._colorbar.ax.get_position()
        except Exception:
            return

        style = self._colorbar_style()
        # 纵向：shrink=0 时与主图等高；否则按比例收缩并纵向居中
        if style.shrink <= 0:
            bar_h = main.height
        else:
            bar_h = main.height * float(np.clip(style.shrink, 0.05, 1.0))
        bar_y0 = main.y0 + (main.height - bar_h) / 2.0

        # 横向：主图右侧留 pad，然后把"主图 + 色条"整体居中
        bar_x0 = main.x1 + style.pad
        width = (bar_x0 + style.fraction) - main.x0
        shift = (1.0 - width) / 2.0 - main.x0 if width > 0 else 0.0

        self.ax.set_position([main.x0 + shift, main.y0, main.width, main.height])
        self._colorbar.ax.set_position(
            [bar_x0 + shift, bar_y0, style.fraction, bar_h])

    def _open_colorbar_dialog(self):
        """双击颜色条时打开；没有颜色条就提示一下。"""
        if getattr(self, "_colorbar", None) is None:
            self.log_ready.emit("ℹ️ 当前视图没有颜色条，先画一张带色标的图再双击。")
            return
        self._colorbar_dialog.exec()

    def _hit_region(self, event, tick_band: float = 55.0, margin_px: float = 8.0) -> str:
        """双击位置的归属：'x' / 'y' / 'inside' / 'none' / 'outside'。

        判定用的是**像素**（`ax.bbox` 是显示坐标），因此与对数轴、数据范围无关。

        * `x`：底部轴带 —— 底边内侧 `margin_px`，或下方 `tick_band` 内的刻度/标签区；
        * `y`：左侧轴带 —— 左边内侧 `margin_px`，或左侧 `tick_band` 内的刻度/标签区；
        * `none`：上方/右方的边框（没有刻度文字，按用户要求不弹窗）；
        * `inside`：绘图区内部（留给 Plot Settings）；
        * `outside`：坐标轴之外的图面空白（留给 Ratio）。
        """
        axes = getattr(self, "ax", None)
        if axes is None:
            return "outside"
        try:
            bbox = axes.bbox
            x, y = float(event.x), float(event.y)
        except Exception:
            return "outside"

        in_x_span = bbox.x0 <= x <= bbox.x1
        in_y_span = bbox.y0 <= y <= bbox.y1

        # 底部：横轴带（含下方刻度与标签区）
        if in_x_span and (bbox.y0 - tick_band) <= y <= (bbox.y0 + margin_px):
            return "x"
        # 左侧：纵轴带
        if in_y_span and (bbox.x0 - tick_band) <= x <= (bbox.x0 + margin_px):
            return "y"
        # 上方/右侧边框：不弹窗
        if in_x_span and y >= bbox.y1 - margin_px:
            return "none"
        if in_y_span and x >= bbox.x1 - margin_px:
            return "none"
        if in_x_span and in_y_span:
            return "inside"
        return "outside"

    def _on_figure_double_click(self, event):
        """figure 上的双击分流（用户要求按位置弹不同窗口）。

        | 双击位置 | 弹窗 |
        |---|---|
        | 颜色条 | Colorbar Settings |
        | 横轴（底部轴带） | X Axis |
        | 纵轴（左侧轴带） | Y Axis |
        | 绘图区内部 | Plot Settings（颜色/色标/网格） |
        | 图面空白（轴外） | Frame & Ratio |
        | 上/右边框 | 不弹窗 |

        注意：`extend`（尖头/平头）必须在创建 colorbar 时决定，
        所以改完样式会触发重绘，而不是就地改三角形。
        """
        if not getattr(event, "dblclick", False):
            return

        colorbar = getattr(self, "_colorbar", None)
        if colorbar is not None and getattr(event, "inaxes", None) is getattr(colorbar, "ax", None):
            self._open_colorbar_dialog()
            return

        region = self._hit_region(event)
        if region == "x":
            self._open_x_axis_dialog()
        elif region == "y":
            self._open_y_axis_dialog()
        elif region == "inside":
            self._open_plot_settings()
        elif region == "outside":
            self._open_ratio_dialog()
        # region == "none"：上/右边框，什么都不做

    def _curve_style(self) -> CurveStyle:
        """线与点**分开**控制：线宽/线型/透明度 与 标记形状/大小/边宽各管各的。"""
        def _value(widget_name, fallback):
            widget = getattr(self, widget_name, None)
            return float(widget.value()) if widget is not None else fallback

        marker_label = (self.dd_marker_shape.currentText()
                        if hasattr(self, "dd_marker_shape") else "圆点")
        line_style = self.dd_line_style.currentData() if hasattr(self, "dd_line_style") else "-"
        return CurveStyle(
            linewidth=_value("spin_line_width", 1.2),
            linestyle=line_style or "-",
            alpha=_value("spin_alpha", 0.85),
            marker=marker_label,
            markersize=_value("spin_marker_size", 2.4),
            markeredgewidth=_value("spin_marker_edge", 0.0),
            show_edge=(self.cb_marker_edge.isChecked()
                       if hasattr(self, "cb_marker_edge") else True),
        )

    def _y_offset_step(self) -> float:
        """电流的纵向偏移步长；未勾选时返回 0。"""
        if not getattr(self, "cb_y_offset", None) or not self.cb_y_offset.isChecked():
            return 0.0
        return float(self.spin_y_offset.value())

    def _offset_suffix(self, step: float) -> str:
        return f" (+ k×{step:g} $\\Omega$)" if step > 0 else ""

    def _show_grid(self) -> bool:
        """是否画网格：由 Plot Settings 的开关决定（默认关 —— 热图不该被网格盖住）。"""
        box = getattr(self, "cb_show_grid", None)
        return True if box is None else bool(box.isChecked())

    def _apply_scientific_grid(self, ax, title, xlabel, ylabel, is_3d=False, show_grid=None):
        if show_grid is None:
            show_grid = self._show_grid()
        if show_grid:
            ax.grid(True, which='major', color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
            if not is_3d:
                ax.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.2)
        else:
            ax.grid(False)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(xlabel, fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')

        # 字体 / 刻度（粗细·长度·数字显隐）/ 边框粗细 —— 必须放在所有 return **之前**。
        # 之前它排在"等比例"分支后面，而该分支会提前 return，
        # 导致开了等比例时字体/刻度设置全部被静默跳过（用户报告"纵轴数字关不掉"）。
        apply_text_and_frame(ax, self._text_style())
        
        h_val = self.spin_aspect_h.value()
        w_val = self.spin_aspect_w.value()
        # 有纵向偏移时纵轴不再是纯 -Z''，等比例没有意义 -> 自动退出
        offset_on = self._y_offset_step() > 0
        equal_aspect = bool(getattr(self, "cb_equal_aspect", None) is not None
                            and self.cb_equal_aspect.isChecked() and not offset_on)

        # 手动坐标范围必须在"等比例"提前 return **之前**应用：
        # 等比例默认勾选，早先它先 return，手动轴范围就被静默跳过（Nyquist 上完全失效）。
        if not is_3d:
            # 手动坐标范围（style/axes.py）：对数轴按 log10 输入换算成数据值。
            # 电压折叠轴的纵轴单位是"位置"，所以这时不套用手动 Y 范围（只套用 X）。
            limits = self._axis_limits()
            voltage_mode = bool(getattr(self, "cb_axis_voltage", None) is not None
                                and self.cb_axis_voltage.isChecked())
            if limits is not None and voltage_mode:
                limits = AxisLimits(x_min=limits.x_min, x_max=limits.x_max,
                                    log10_x=limits.log10_x)
            apply_axis_limits(ax, limits)
            self._refresh_axis_button()

        if not is_3d and equal_aspect and ax.get_xscale() == "linear" \
                and ax.get_yscale() == "linear":
            # 关键：等比例让 1 Ω 在横纵方向一样长，Nyquist 弧才不会被竖向拉长。
            # 之前只用 Ratio(H:W) 定画框：数据 x 跨 4000、y 跨 1400 而画框 3:4 时，
            # 纵向放大倍率约 2.1 倍 —— 用户看到的就是"每条线在纵轴明显拉得更开"。
            ax.set_aspect('equal', adjustable='box')
            return
        if w_val > 0:
            if is_3d:
                ax.set_box_aspect((w_val, w_val * 0.75, h_val))
            else:
                ax.set_box_aspect(h_val / w_val)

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

    def _load_overlay_curves(self, files):
        """用统一读取层加载叠加视图曲线；返回 (曲线列表, 跳过清单)。

        原先两处都是 `np.loadtxt(delimiter=... if .csv else None)` + 裸 `except: continue`：
        分隔符猜错或编码不符时曲线会**静默消失**。现在由 core.io 负责解析并回报原因。
        """
        curves, skipped = [], []
        read_notes = []
        for path in files:
            try:
                eis = read_eis(path)
            except Exception as exc:
                skipped.append(f"{os.path.basename(path)}（{exc}）")
                continue
            # 读取层的说明（编码回退、剔除无效行、合并重复频点、虚部符号约定…）
            # 必须让用户看到：叠加图里"点变少了"多半就是这些原因，不能静默
            for note in (eis.notes or []):
                read_notes.append(f"{os.path.basename(path)}：{note}")
            curves.append({
                0: eis.freq,
                1: np.real(eis.z_exp),
                2: np.imag(eis.z_exp),
                3: np.abs(eis.z_exp),
                4: np.degrees(np.angle(eis.z_exp)),
                5: -np.imag(eis.z_exp),
            })
        if skipped:
            shown = "；".join(skipped[:5])
            more = f" 等 {len(skipped)} 个" if len(skipped) > 5 else ""
            self.log_ready.emit(f"⚠️ EIS 叠加视图跳过 {len(skipped)} 个文件: {shown}{more}")
        if read_notes:
            shown_notes = "；".join(read_notes[:3])
            more_notes = f" 等 {len(read_notes)} 条" if len(read_notes) > 3 else ""
            self.log_ready.emit(
                f"ℹ️ EIS 读取说明（点变少的常见来源）: {shown_notes}{more_notes}")
        return curves, skipped

    def _render_current_view(self):
        """绘图槽入口：任何绘图异常都就地降级为日志 + 画布提示，绝不抛出槽外。

        抛出槽外会让 PyQt6 终止整个进程（实测 0xC0000409），用户会丢掉所有未导出的结果。
        """
        try:
            self._render_current_view_impl()
        except Exception as exc:
            traceback.print_exc()
            self.log_ready.emit(f"❌ 绘图失败（已拦截，程序继续运行）: {type(exc).__name__}: {exc}")
            self.fig.clear()
            self.ax = self.fig.add_subplot(111)
            self.ax.text(0.5, 0.5, f"Plot failed (caught, app still running):\n{type(exc).__name__}: {exc}",
                         ha='center', va='center', transform=self.ax.transAxes,
                         color='#D95319', fontsize=11, wrap=True)
            self.ax.axis('off')
            self.canvas.draw()

    def _render_current_view_impl(self):
        self.fig.clear()
        # 清掉上一次的颜色条引用：`fig.clear()` 已把它销毁，
        # 若不清空，双击颜色条会去操作一个已销毁的轴（且测试里会误判"设置生效"）。
        self._colorbar = None
        current_mode = self.dd_panel_view.currentText()
        style = self.dd_render_style.currentText()
        cmap_key = self.dd_cmap.currentData()
        
        if not style: 
            return 

        if current_mode == "EIS Data Overlay":
            pre_dir = self.edit_pre_dir.text()
            files = get_valid_input_eis_files(pre_dir, prefix=self.edit_pre_prefix.text())
            if not files:
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "EIS Data Preview", "Z' ($\\Omega$)", "-Z'' ($\\Omega$)")
                self.canvas.draw()
                return

            x_idx = self.dd_eis_x.currentIndex()
            y_idx = self.dd_eis_y.currentIndex()
            x_label = self.dd_eis_x.currentText()
            y_label = self.dd_eis_y.currentText()
            curves, _ = self._load_overlay_curves(files)
            total_lines = len(curves)

            if "Nyquist Overlay" in style:
                # 原位 EIS 演化的标准画法：-Z'' vs Z'，按序列用统一色阶叠加 + 色标
                self.fig.subplots_adjust(left=0.14, right=0.86, top=0.92, bottom=0.14)
                self.ax = self.fig.add_subplot(111)
                sequence_palette = sequence_colors(max(1, total_lines), cmap_key,
                                          colors=self._custom_colors_arg(),
                                          reverse=self._cmap_reverse())
                offset_step = self._y_offset_step()
                drawn = 0
                for idx, v in enumerate(curves):
                    try:
                        z_real = np.asarray(v[1], dtype=float)          # Z'/ohm
                        z_imag = np.asarray(v[5], dtype=float)          # -Z''/ohm
                        if not np.isfinite(z_imag).any() or np.allclose(z_imag, 0.0):
                            z_imag = -np.asarray(v[2], dtype=float)     # 退化为 -Z''
                        mask = np.isfinite(z_real) & np.isfinite(z_imag)
                        if mask.sum() < 2:
                            continue
                        y_shift = idx * offset_step
                        # 每个频点都画标记（用户明确要求：不要把点稀疏化）。
                        # 之前用 markevery=step 每 ~12 点才标一个，看起来像"点被删了"。
                        # 统一走 style.curves 的绘制入口：标记选"球体（3D 近似）"时
                        # 会用三层叠加伪造球面明暗（matplotlib 的 marker 本身没有明暗）。
                        draw_curve_with_style(
                            self.ax, z_real[mask], z_imag[mask] + y_shift,
                            sequence_palette[min(idx, len(sequence_palette) - 1)],
                            self._curve_style())
                        drawn += 1
                    except Exception:
                        continue

                if drawn == 0:
                    self.ax.text(0.5, 0.5,
                                 "No Nyquist curves drawn:\nno usable Z' / Z'' columns in these files",
                                 ha='center', va='center', transform=self.ax.transAxes,
                                 color='#D95319', fontsize=11)
                    self.ax.set_title("Nyquist Overlay (0 spectra)", fontweight='bold')
                    self.canvas.draw()
                    return

                # 色标：序列（时间）方向；色阶来自 style.colors（含 under/over 边界色）
                from matplotlib.cm import ScalarMappable
                from matplotlib.colors import Normalize
                cbar_style = self._colorbar_style()
                bar_cmap = build_cmap(cmap_key, colors=self._custom_colors_arg(),
                                      reverse=self._cmap_reverse())
                sm = ScalarMappable(norm=Normalize(vmin=1, vmax=max(2, total_lines)),
                                    cmap=bar_cmap)
                sm.set_array([])
                bar = self._create_colorbar(sm, extend="neither",
                                            label="Sequence / Time index")
                # 只有不做纵向上移时才是真正的 Nyquist，等比例才有意义
                equal_checked = bool(getattr(self, "cb_equal_aspect", None) is not None
                                     and self.cb_equal_aspect.isChecked())
                if offset_step <= 0 and equal_checked:
                    self.ax.set_aspect('equal', adjustable='box')   # 等比例但不改数据范围
                self.ax.margins(0.05)
                self._apply_scientific_grid(
                    self.ax, f"Nyquist Overlay ({drawn} spectra)", "Z' ($\\Omega$)",
                    "-Z'' ($\\Omega$)" + self._offset_suffix(offset_step))
                self.canvas.draw()
                return

            if "3D Waterfall Point-Line" in style and total_lines >= 3:
                self.fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
                self.ax = self.fig.add_subplot(111, projection='3d')
                # 统一走 sequence_colors：直接 plt.get_cmap("custom") 会抛 ValueError
                waterfall_palette = sequence_colors(max(1, total_lines), cmap_key,
                                                    colors=self._custom_colors_arg(),
                                                    reverse=self._cmap_reverse())

                for idx, v in enumerate(curves):
                    line_color = waterfall_palette[min(idx, len(waterfall_palette) - 1)]
                    x_data = v[x_idx]
                    y_data = np.full_like(x_data, idx, dtype=float)
                    z_data = v[y_idx]
                    self.ax.plot(x_data, y_data, z_data, linestyle='-', marker='o', 
                                 markersize=2.5, color=line_color, linewidth=1.2, alpha=0.8)
                
                self.ax.set_zlabel(y_label, fontweight='bold')
                self._apply_scientific_grid(self.ax, f"EIS 3D Waterfall Profile ({total_lines} lines)", x_label, "Sequential Chronological Index", is_3d=True)
            else:
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                self.ax = self.fig.add_subplot(111)

                offset_step = self._y_offset_step()
                plane_palette = sequence_colors(max(1, total_lines), cmap_key,
                                               colors=self._custom_colors_arg(),
                                           reverse=self._cmap_reverse())
                for idx, v in enumerate(curves):
                    draw_curve_with_style(
                        self.ax, v[x_idx], v[y_idx] + idx * offset_step,
                        plane_palette[min(idx, len(plane_palette) - 1)],
                        self._curve_style())

                if x_idx == 0: 
                    self.ax.set_xscale('log')
                if y_idx == 0: 
                    self.ax.set_yscale('log')
                self._apply_scientific_grid(
                    self.ax, f"EIS Plane Curve Overlay ({total_lines} lines)", x_label,
                    y_label + self._offset_suffix(offset_step), is_3d=False)
                
            self.canvas.draw()
            self._refresh_plot_settings_button()
            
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

            # 每次调整色标/字号/坐标范围都会重新触发本函数 —— 早先每次都把目录里所有 CSV
            # 重新读一遍。按 (文件列表, mtime, 列名) 缓存解析结果，控件抖动时不再重复读盘。
            try:
                cache_key = (tuple(files), tuple(os.path.getmtime(f) for f in files), x_col, y_col)
            except OSError:
                cache_key = None
            cached = getattr(self, "_drt_preview_cache", None)
            if cache_key is not None and cached is not None and cached[0] == cache_key:
                all_data, skipped_curves = cached[1]
            else:
                all_data = []
                skipped_curves = []
                for fpath in files:
                    name = os.path.basename(fpath)
                    try:
                        df = pd.read_csv(fpath)
                    except Exception as exc:
                        skipped_curves.append(f"{name} (读取失败: {exc})")
                        continue
                    if x_col not in df.columns or y_col not in df.columns:
                        skipped_curves.append(f"{name} (缺少列 {x_col} / {y_col})")
                        continue
                    all_data.append((df[x_col].values, df[y_col].values))
                if cache_key is not None:
                    self._drt_preview_cache = (cache_key, (all_data, skipped_curves))

            if skipped_curves:
                shown = "; ".join(skipped_curves[:5])
                more = f" ... 另有 {len(skipped_curves) - 5} 个" if len(skipped_curves) > 5 else ""
                self.log_ready.emit(f"⚠️ DRT 预览跳过 {len(skipped_curves)} 个文件: {shown}{more}")

            valid_files_count = len(all_data)
            if valid_files_count == 0:
                self.ax = self.fig.add_subplot(111)
                self._apply_scientific_grid(self.ax, "DRT Result Preview", x_col, y_col)
                self.canvas.draw()
                return

            self.ax = self.fig.add_subplot(111)

            if "Plane Curve" in style:
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                plane_palette = sequence_colors(max(1, valid_files_count), cmap_key,
                                                colors=self._custom_colors_arg(),
                                                reverse=self._cmap_reverse())
                for idx, (xv, yv) in enumerate(all_data):
                    line_color = plane_palette[min(idx, len(plane_palette) - 1)]
                    self.ax.plot(xv, yv, '-', color=line_color, linewidth=1.5, alpha=0.8)
                
                if x_col in ["Tau_s", "Freq_Hz"]:
                    self.ax.set_xscale('log')
                self.ax.set_ylim(bottom=0)
                self._apply_scientific_grid(self.ax, f"DRT Plane Curves ({valid_files_count} lines)", x_col, y_col)
                
            elif "2D Map" in style:
                self.fig.subplots_adjust(left=0.15, right=0.82, top=0.92, bottom=0.15)

                if valid_files_count < 2:
                    # contourf 要求 z 至少为 (2, 2)；只有一个谱时必须给提示而不是抛异常。
                    self.ax.text(0.5, 0.5, "2D Map requires at least 2 spectra\n(only 1 DRT result found in the folder)",
                                 ha='center', va='center', transform=self.ax.transAxes,
                                 color='#D95319', fontsize=12)
                    self._apply_scientific_grid(self.ax, "DRT 2D Contour Map", x_col, "Chronological Step Index (p -> n)")
                    return

                x_mesh, _, z_matrix = build_common_grid(all_data, x_col)
                if z_matrix is None:
                    self.ax.text(0.5, 0.5, "No usable DRT curves to map.", ha='center', va='center',
                                 transform=self.ax.transAxes, color='gray', fontsize=12)
                    self._apply_scientific_grid(self.ax, "DRT 2D Contour Map", x_col, "Chronological Step Index (p -> n)")
                    return

                v_enabled, v_start, v_end, v_back = self._voltage_axis()
                n_steps = int(z_matrix.shape[0])
                # 纵轴坐标始终是**位置**（0 = 下边沿）；电压是贴在位置上的**刻度标签**。
                # 这样才是"下边沿 1.5V / 中间 4.3V / 上边沿 1.5V" —— 折叠轴。
                # （若把电压直接当坐标，4.3 只能落在顶端，不可能在中间。）
                y_axis_values = np.arange(n_steps)
                y_axis_label = "Potential (V)" if v_enabled else "Chronological Step Index (p -> n)"
                X_mesh, Y_mesh = np.meshgrid(x_mesh, y_axis_values)

                # 色标范围钳制：超出 [vmin, vmax] 用边界颜色（默认），也可手动设范围与越界色
                cbar_style = self._colorbar_style()
                limits = self._color_limits_for(z_matrix)
                # 平头要把 extend 作用在 **contour 本身**：contourf 的 colorbar 会从
                # ContourSet 推导 extend，单给 fig.colorbar(extend=…) 会被忽略（实测）。
                extend_mode = resolve_extend(limits.extend, cbar_style.flat_ends)
                plot_cmap = limits.cmap
                z_plot = z_matrix
                if cbar_style.flat_ends:
                    # 平头（extend='neither'）时 contourf **不画**超范围值 —— 会留白色空洞，
                    # 于是"over 颜色没生效"（用户报告）。改法：数据夹到范围内，
                    # 再把 under/over 颜色烤进色阶两端，这样越界值也上色且色条齐平。
                    plot_cmap = bake_boundary_colors(
                        limits.cmap,
                        self.edit_under.text() if hasattr(self, "edit_under") else None,
                        self.edit_over.text() if hasattr(self, "edit_over") else None)
                    z_plot = np.clip(z_matrix, limits.vmin, limits.vmax)
                levels = np.linspace(limits.vmin, limits.vmax, 101)
                contour_plot = self.ax.contourf(
                    X_mesh, Y_mesh, z_plot, levels=levels, cmap=plot_cmap,
                    vmin=limits.vmin, vmax=limits.vmax, extend=extend_mode)

                # 以前用固定 add_axes([0.85, …]) —— 那样"与图间距"控件就管不到它。
                # 改成 ax= + pad/fraction，让颜色条设置对所有风格一致生效。
                cbar = self._create_colorbar(contour_plot, extend=extend_mode,
                                             label=y_col)     # 双击颜色条可弹设置窗
                self.log_ready.emit(f"ℹ️ 色标 {limits.describe()}")

                if x_col in ["Tau_s", "Freq_Hz"]:
                    self.ax.set_xscale('log')
                self._apply_scientific_grid(self.ax, "DRT 2D Contour Map", x_col, y_axis_label)

                if v_enabled and n_steps >= 2:
                    # 折叠轴：位置 0 → 电压初；位置中点 → 电压末；位置末 → 电压回
                    # 只标三处：下边沿、折返点、上边沿（中间电压不显示）；
                    # 上下边沿的标签位置可分别上下移动（style/axes.folded_tick_positions）
                    bottom_shift = (float(self.spin_bottom_label_shift.value())
                                    if hasattr(self, "spin_bottom_label_shift") else 0.0)
                    top_shift = (float(self.spin_top_label_shift.value())
                                 if hasattr(self, "spin_top_label_shift") else 0.0)
                    stops = folded_tick_positions(n_steps, bottom_shift, top_shift)
                    self.ax.set_yticks(stops)
                    self.ax.set_yticklabels([f"{v_start:g}", f"{v_end:g}", f"{v_back:g}"])
                
            elif "Ridge Plot" in style:
                self.fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.15)
                
                max_peak = np.max([np.max(yv) for _, yv in all_data]) if len(all_data) > 0 else 1.0
                vertical_spacing = max_peak * 0.12

                max_peak = np.max([np.max(yv) for _, yv in all_data]) if len(all_data) > 0 else 1.0
                vertical_spacing = max_peak * 0.12
                ridge_cmap = build_cmap(cmap_key, colors=self._custom_colors_arg(),
                                        reverse=self._cmap_reverse())

                for idx in range(valid_files_count - 1, -1, -1):
                    xv, yv = all_data[idx]
                    y_base = idx * vertical_spacing
                    y_wave = yv + y_base
                    line_color = ridge_cmap(idx / max(1, valid_files_count - 1))

                    self.ax.fill_between(xv, y_base, y_wave, facecolor=line_color, edgecolor='whitesmoke', linewidth=0.3, alpha=0.85, zorder=idx)
                    self.ax.plot(xv, y_wave, color='black', linewidth=0.8, alpha=0.9, zorder=idx + 0.5)


                # 颜色编码"第几条谱"（层序号），却没有色标 —— 这里补一条
                if valid_files_count >= 2:
                    from matplotlib.cm import ScalarMappable
                    from matplotlib.colors import Normalize

                    mappable = ScalarMappable(
                        norm=Normalize(vmin=0, vmax=valid_files_count - 1),
                        cmap=ridge_cmap)
                    mappable.set_array([])
                    self._create_colorbar(mappable, extend="neither",
                                          label="Step index (p → n)")
                if x_col in ["Tau_s", "Freq_Hz"]:
                    self.ax.set_xscale('log')
                # 纵轴用电压时，标签也要跟着变成电位
                v_enabled, v_start, v_end, v_back = self._voltage_axis()
                ridge_ylabel = ("Potential (V)" if v_enabled
                                else f"{y_col} + Cascade Offset")
                self._apply_scientific_grid(
                    self.ax, "DRT Ridge Plot Profile", x_col, ridge_ylabel)

                if v_enabled and valid_files_count >= 2:
                    # 山脉图的纵轴是"序号 × 层间距"，所以折叠刻度要换算到数值位置
                    bottom_shift = (float(self.spin_bottom_label_shift.value())
                                    if hasattr(self, "spin_bottom_label_shift") else 0.0)
                    top_shift = (float(self.spin_top_label_shift.value())
                                 if hasattr(self, "spin_top_label_shift") else 0.0)
                    index_positions = folded_tick_positions(
                        valid_files_count, bottom_shift, top_shift)
                    self.ax.set_yticks([p * vertical_spacing for p in index_positions])
                    self.ax.set_yticklabels(
                        [f"{v_start:g}", f"{v_end:g}", f"{v_back:g}"])
                    
                if x_col in ["Tau_s", "Freq_Hz"]:
                    self.ax.set_xscale('log')

            elif "3D Relief" in style:
                # 用户要求：**只给曲面着色，曲线下方不填充**。
                # 做法：把每条曲线当作曲面的一个"行"，用 pcolormesh 连接相邻行（曲面本身），
                # 并把强度低于阈值的单元**掩掉**（不画）—— 于是低强度区域是白的，
                # 而不是把"基线到曲线"整片填实。
                x_mesh, _, z_matrix = build_common_grid(all_data, x_col)
                if z_matrix is None or not z_matrix.size:
                    self.ax.text(0.5, 0.5, "No usable DRT curves to map.",
                                 ha='center', va='center',
                                 transform=self.ax.transAxes, color='gray', fontsize=12)
                    self.canvas.draw()
                    return

                v_enabled, v_start, v_end, v_back = self._voltage_axis()
                n_rows = int(z_matrix.shape[0])
                limits = self._color_limits_for(z_matrix)
                x_row = np.asarray(x_mesh, dtype=float)
                rows = np.arange(n_rows, dtype=float)

                # 曲面几何：每一行的 y 就是该行的 γ（不叠基线、不向下填充）
                X_mesh, _ = np.meshgrid(x_row, rows)
                vertical_spacing = max(float(np.nanmax(z_matrix)) * 0.12, 1e-9)
                baselines = rows * vertical_spacing
                Y_mesh = baselines[:, None] + z_matrix

                # 低于 12% 强度的区域不画（留白）；掩码后 pcolormesh 不会填这些格子
                span = max(limits.vmax - limits.vmin, 1e-9)
                floor = limits.vmin + 0.12 * span
                masked = np.ma.masked_less(z_matrix, floor)

                mesh = self.ax.pcolormesh(X_mesh, Y_mesh, masked, shading='gouraud',
                                          cmap=limits.cmap, vmin=limits.vmin,
                                          vmax=limits.vmax)
                cbar = self._create_colorbar(mesh, extend=limits.extend, label=y_col)

                if x_col in ["Tau_s", "Freq_Hz"]:
                    self.ax.set_xscale('log')
                self._apply_scientific_grid(
                    self.ax, "DRT 3D Relief Surface", x_col,
                    "Potential (V)" if v_enabled else "Chronological Step Index (p -> n)")
                # 场图不适用等比例：x 跨多个数量级、y 跨几十行，equal 会把画框压成细条
                self.ax.set_aspect('auto')
                if v_enabled and n_rows >= 2:
                    bottom_shift = (float(self.spin_bottom_label_shift.value())
                                    if hasattr(self, "spin_bottom_label_shift") else 0.0)
                    top_shift = (float(self.spin_top_label_shift.value())
                                 if hasattr(self, "spin_top_label_shift") else 0.0)
                    # 这条轴的坐标是"层基线 + γ"（0 … n·层间距+γmax），
                    # 所以刻度要落在**基线**上：行号 × 层间距。
                    # （早先直接用行号当刻度，三个标签全挤在轴底部 —— 用户报过。）
                    stops = folded_tick_positions(n_rows, bottom_shift, top_shift)
                    self.ax.set_yticks([p * vertical_spacing for p in stops])
                    self.ax.set_yticklabels(
                        [f"{v_start:g}", f"{v_end:g}", f"{v_back:g}"])
                self.log_ready.emit(f"ℹ️ 立体阴影面 {limits.describe()}")

            # 先画一次：此时 box_aspect（Ratio）才真正作用到主图位置上；
            # 之后按实际位置对齐色条并重画。
            # 注意：每次 draw 都会重新套用 box_aspect，位置可能再漂一点，
            # 所以这里迭代到"色条与主图等高"收敛为止（最多 3 轮）。
            self.canvas.draw()
            if getattr(self, "_colorbar", None) is not None:
                for _ in range(3):
                    self._center_plot_group()
                    self.canvas.draw()
                    if abs(self._colorbar.ax.get_position().height
                           - self.ax.get_position().height) < 1e-3:
                        break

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
                                    resume=self.cb_resume.isChecked())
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
            shown = "; ".join(f"{name}（{reason}）" for name, reason in skipped[:5])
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
