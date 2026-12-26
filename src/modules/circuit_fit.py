# src/modules/circuit_fit.py
"""EIS 等效电路拟合模块（独立页面）。

功能：
* 加载一条 EIS 谱（走统一读取层 `core.io.read_eis`）；
* 手动模式：4 个命名模型 + 11 个扩展预设（由电路 DSL 构造），用
  `core.circuit_fit.fit_circuit` / `fit_network` 做复数非线性最小二乘拟合；
* 自动模式：后台 `CircuitSearchWorker` 调用 `core.circuit_search.search_circuits`，
  用 R/C/L/CPE/W/Ws/Wo 等元件从 15 个种子自动邻域扩展、BIC/AICc 排名与诊断，
  候选表点击即可叠加参数/曲线/残差；
* 右侧显示实测 + 拟合 Nyquist、Bode（|Z| 与相位）与相对残差；
* 左侧列出参数、标准误差、派生量（RQ 支路的 CPE Q、特征频率 f0）与拟合优度；
* 可将逐频点拟合曲线导出为 CSV。
"""

from __future__ import annotations

import logging
import os
import threading

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from core.circuit_dsl import Element, Parallel, Series
from core.circuit_fit import (
    CIRCUIT_MODELS, CIRCUIT_MODEL_CHOICES, DEFAULT_MODEL_KEY, DEFAULT_WEIGHTING, WEIGHTINGS,
    export_fit_curve, fit_circuit, fit_network,
)
from core.circuit_search import (
    CircuitSearchConfig, CircuitSearchResult, default_seed_circuits,
    export_search_candidates, search_circuits,
)
from core.circuit_report import default_report_path, write_fit_report
from core.io import read_eis
from modules.circuit_builder import CircuitBuilderDialog, CircuitSchematicView

_LOGGER = logging.getLogger(__name__)

_LEGACY_MODEL_KEYS = tuple(key for _label, key in CIRCUIT_MODEL_CHOICES
                           if isinstance(key, str))
# 四个命名模型只用于手动拟合；这里用等价的 DSL 拓扑画原理图（不改变拟合参数名）。
_LEGACY_SCHEMATIC = dict(zip(_LEGACY_MODEL_KEYS, default_seed_circuits()[:4]))


class CircuitPlotPanel(QWidget):
    """右侧绘图区：电路原理图 + Nyquist / Bode / 残差三个视图 + 空状态占位。"""

    def __init__(self):
        super().__init__()
        self.freq = None
        self.z_exp = None
        self.result = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("<b>View:</b>"))
        self.dd_view = QComboBox()
        self.dd_view.addItem("Nyquist (measured + fit)", "nyquist")
        self.dd_view.addItem("Bode (|Z| & phase)", "bode")
        self.dd_view.addItem("Residuals", "residuals")
        self.dd_view.currentIndexChanged.connect(self.render)
        bar.addWidget(self.dd_view)
        bar.addStretch(1)
        layout.addLayout(bar)

        self.schematic_view = CircuitSchematicView()
        self.schematic_view.setMinimumHeight(105)
        self.schematic_view.setMaximumHeight(290)
        layout.addWidget(self.schematic_view)

        self.fig = Figure(figsize=(7, 5), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas, 1)
        self.render()

    # ------------------------------------------------------------------ 数据
    def set_measurement(self, freq, z_exp):
        self.freq = np.asarray(freq, dtype=float).copy()
        self.z_exp = np.asarray(z_exp, dtype=complex).copy()
        self.result = None
        self.render()

    def set_result(self, result):
        self.result = result
        self.render()

    def set_circuit(self, circuit):
        """更新右侧上方原理图（模型/候选切换时调用）；None 显示占位。"""
        self.schematic_view.set_circuit(circuit)

    def clear_result(self):
        self.result = None
        self.render()

    def clear(self):
        self.freq = None
        self.z_exp = None
        self.result = None
        self.render()

    # ------------------------------------------------------------------ 绘制
    def _placeholder(self, message: str):
        ax = self.fig.add_subplot(111)
        ax.set_axis_off()
        ax.text(0.5, 0.5, message, ha="center", va="center",
                transform=ax.transAxes, color="#6B7280", fontsize=12, wrap=True)
        self.canvas.draw()

    def render(self, *_):
        self.fig.clear()
        view = self.dd_view.currentData() if hasattr(self, "dd_view") else "nyquist"
        if self.freq is None or self.z_exp is None:
            self._placeholder("Load an EIS spectrum to begin.")
            return

        z_exp = self.z_exp
        freq = self.freq
        result = self.result
        if self._is_view(view, "residuals"):
            self._render_residuals(freq, z_exp, result)
        elif self._is_view(view, "bode"):
            self._render_bode(freq, z_exp, result)
        else:
            self._render_nyquist(z_exp, result)
        self.canvas.draw()

    @staticmethod
    def _is_view(view, name) -> bool:
        return str(view or "") == name

    def _render_nyquist(self, z_exp, result):
        ax = self.fig.add_subplot(111)
        ax.plot(np.real(z_exp), -np.imag(z_exp), "o", color="#2F6F8F",
                markersize=5, label="Measured")
        if result is not None:
            ax.plot(np.real(result.z_fit), -np.imag(result.z_fit), "-", color="#D95319",
                    linewidth=1.8, label="Fit")
        ax.set_xlabel("Z' (Ω)", fontweight="bold")
        ax.set_ylabel("-Z'' (Ω)", fontweight="bold")
        ax.set_title("EIS Nyquist — measured" + (" + fit" if result is not None else ""),
                     fontweight="bold")
        ax.grid(True, alpha=0.3)
        try:
            ax.set_aspect("equal", adjustable="box")
        except ValueError as exc:              # 数据范围异常时保留默认比例
            _LOGGER.debug("Nyquist 等比例设置失败（保留默认比例）: %s", exc)
        ax.legend()

    def _render_bode(self, freq, z_exp, result):
        ax_mag = self.fig.add_subplot(211)
        ax_phase = self.fig.add_subplot(212)
        mag = np.abs(z_exp)
        phase = np.degrees(np.angle(z_exp))
        ax_mag.loglog(freq, mag, "o", color="#2F6F8F", markersize=4.5, label="Measured")
        ax_phase.semilogx(freq, phase, "o", color="#2F6F8F", markersize=4.5, label="Measured")
        if result is not None:
            ax_mag.loglog(result.freq, np.abs(result.z_fit), "-", color="#D95319",
                          linewidth=1.8, label="Fit")
            ax_phase.semilogx(result.freq, np.degrees(np.angle(result.z_fit)), "-",
                              color="#D95319", linewidth=1.8, label="Fit")
        ax_mag.set_ylabel("|Z| (Ω)", fontweight="bold")
        ax_mag.set_title("EIS Bode — magnitude & phase", fontweight="bold")
        ax_phase.set_xlabel("Frequency (Hz)", fontweight="bold")
        ax_phase.set_ylabel("Phase (°)", fontweight="bold")
        for axis in (ax_mag, ax_phase):
            axis.grid(True, which="both", alpha=0.25)
            axis.legend()
        self.fig.tight_layout()

    def _render_residuals(self, freq, z_exp, result):
        if result is None:
            self._placeholder("Run a circuit fit to see residuals.")
            return
        ax = self.fig.add_subplot(111)
        mag = np.maximum(np.abs(z_exp), 1e-30)
        rel = result.residuals / mag * 100.0
        ax.semilogx(result.freq, rel.real, "o-", markersize=3.5, label="Re residual")
        ax.semilogx(result.freq, rel.imag, "s-", markersize=3.5, label="Im residual")
        ax.axhline(0.0, color="#555555", linewidth=0.8)
        ax.set_xlabel("Frequency (Hz)", fontweight="bold")
        ax.set_ylabel("Residual / |Z| (%)", fontweight="bold")
        ax.set_title("Fit residuals (relative to |Z|)", fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()


class CircuitSearchWorker(QThread):
    """在后台运行 `search_circuits`，取消采用协作式检查点（不会粗暴终止线程）。"""

    progress = pyqtSignal(str)
    search_done = pyqtSignal(object)   # CircuitSearchResult
    failed = pyqtSignal(str)

    def __init__(self, freq, z_exp, config: CircuitSearchConfig,
                 tau_hints=(), parent=None):
        super().__init__(parent)
        self.freq = np.asarray(freq, dtype=float).copy()
        self.z_exp = np.asarray(z_exp, dtype=complex).copy()
        self.config = config
        self.tau_hints = tuple(tau_hints)
        self._cancel_event = threading.Event()

    def cancel(self):
        self._cancel_event.set()

    def is_cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def run(self):
        try:
            self.progress.emit("Searching seeds and neighbors...")
            result = search_circuits(
                self.freq, self.z_exp, config=self.config,
                tau_hints=self.tau_hints,
                cancel_check=self._cancel_event.is_set,
            )
        except Exception as exc:               # noqa: BLE001 - 把后台异常送回界面线程
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.search_done.emit(result)


class ModCircuitFit(QWidget):
    """EIS 等效电路拟合页面。"""

    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.freq = None
        self.z_exp = None
        self.fit_result = None
        self.current_filename = ""
        self.current_path = None
        self.auto_worker = None
        self.search_result = None
        self._auto_running = False
        self._active_candidate_index = None
        self.last_report_path = None
        self._custom_model_indices = set()
        self.plot_panel = CircuitPlotPanel()
        self._init_ui()

    # ------------------------------------------------------------------ UI
    def _init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        left = QWidget()
        left.setMaximumWidth(470)
        lay = QVBoxLayout(left)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(8)
        main_layout.addWidget(left)
        main_layout.addWidget(self.plot_panel, 1)

        # ---- 1. 数据
        grp_data = QGroupBox("1. EIS Data")
        gd = QVBoxLayout(grp_data)
        self.btn_load = QPushButton("📂 Load EIS Data...")
        self.btn_load.setMinimumHeight(32)
        self.btn_load.clicked.connect(self._handle_load)
        gd.addWidget(self.btn_load)
        self.lbl_file = QLabel("No file loaded.")
        self.lbl_file.setWordWrap(True)
        gd.addWidget(self.lbl_file)
        self.lbl_data = QLabel("")
        self.lbl_data.setWordWrap(True)
        gd.addWidget(self.lbl_data)
        lay.addWidget(grp_data)

        # ---- 2. 模型与选项
        grp_model = QGroupBox("2. Equivalent Circuit")
        gm = QVBoxLayout(grp_model)
        gm.addWidget(QLabel("<b>Circuit model:</b>"))
        self.dd_model = QComboBox()
        for label, key in CIRCUIT_MODEL_CHOICES:
            self.dd_model.addItem(label, key)
        default_index = self.dd_model.findData(DEFAULT_MODEL_KEY)
        if default_index >= 0:
            self.dd_model.setCurrentIndex(default_index)
        self.dd_model.setToolTip("选择等效电路模型；所有参数都带物理上下界")
        self.dd_model.currentIndexChanged.connect(self._on_model_changed)
        gm.addWidget(self.dd_model)
        # 11 个扩展预设 = 种子库去掉与四个命名模型重复的前四项；
        # 手动选它们走 fit_network，自动搜索还能生成这些以外的邻域候选。
        for preset in default_seed_circuits()[4:]:
            self.dd_model.addItem(f"扩展预设 · {preset.formula}", preset)
        self.dd_model.setToolTip(
            "四个命名模型 + 11 个扩展拓扑预设；也可以点击下方 Auto Build 自动扩展搜索")
        self.lbl_model_desc = QLabel("")
        self.lbl_model_desc.setWordWrap(True)
        self.lbl_model_desc.setStyleSheet("color: #4B5563;")
        gm.addWidget(self.lbl_model_desc)
        self.btn_builder = QPushButton("🧩 Circuit Builder / Set My Circuit...")
        self.btn_builder.setToolTip(
            "打开可视化电路设置控件：选择元件（R/C/L/CPE/W/Ws/Wo），增删并设置串/并联，"
            "实时查看电路原理图；接受后自动用你的电路做 fit_network 多起点拟合。"
        )
        self.btn_builder.clicked.connect(self._open_circuit_builder)
        gm.addWidget(self.btn_builder)

        gm.addWidget(QLabel("<b>Weighting:</b>"))
        self.dd_weighting = QComboBox()
        for key, label in WEIGHTINGS.items():
            self.dd_weighting.addItem(label, key)
        index = self.dd_weighting.findData(DEFAULT_WEIGHTING)
        if index >= 0:
            self.dd_weighting.setCurrentIndex(index)
        self.dd_weighting.setToolTip("残差权重：uniform 等权；modulus 1/|Z|；proportional 1/|Z|²")
        self.dd_weighting.currentIndexChanged.connect(self._on_options_changed)
        gm.addWidget(self.dd_weighting)
        self.lbl_weighting_hint = QLabel("")
        self.lbl_weighting_hint.setWordWrap(True)
        self.lbl_weighting_hint.setStyleSheet("color: #B45309;")
        self.lbl_weighting_hint.setVisible(False)
        gm.addWidget(self.lbl_weighting_hint)
        self.dd_weighting.currentIndexChanged.connect(self._update_weighting_hint)

        self.cb_robust = QCheckBox("Robust loss (soft-L1, 抗离群点)")
        self.cb_robust.setToolTip("用 soft-L1 损失降低个别坏频点的影响")
        self.cb_robust.toggled.connect(self._on_options_changed)
        gm.addWidget(self.cb_robust)

        self.btn_fit = QPushButton("🔌 Run Circuit Fit")
        self.btn_fit.setMinimumHeight(34)
        self.btn_fit.setStyleSheet("background-color: #0072BD; color: white; font-weight: bold;")
        self.btn_fit.setEnabled(False)
        self.btn_fit.clicked.connect(self._run_fit)
        gm.addWidget(self.btn_fit)
        lay.addWidget(grp_model)

        # ---- 2b. 自动建立电路
        grp_auto = QGroupBox("2b. Auto Circuit Builder")
        ga = QVBoxLayout(grp_auto)
        lbl_units = QLabel(
            "Units: R · C · L · CPE(Q) · W · Ws · Wo\n"
            "15 seed circuits → automatic neighbor expansion → BIC/AICc ranking"
        )
        lbl_units.setWordWrap(True)
        lbl_units.setStyleSheet("color: #4B5563;")
        ga.addWidget(lbl_units)

        self.lbl_auto_status = QLabel("Load EIS data, then click Auto Build.")
        self.lbl_auto_status.setWordWrap(True)
        ga.addWidget(self.lbl_auto_status)
        self.progress_auto = QProgressBar()
        self.progress_auto.setRange(0, 0)
        self.progress_auto.setTextVisible(False)
        self.progress_auto.setFixedHeight(8)
        self.progress_auto.setVisible(False)
        ga.addWidget(self.progress_auto)

        auto_buttons = QHBoxLayout()
        self.btn_auto_search = QPushButton("🧠 Auto Build Circuit && Fit")
        self.btn_auto_search.setMinimumHeight(34)
        self.btn_auto_search.setStyleSheet(
            "background-color: #6D28D9; color: white; font-weight: bold;")
        self.btn_auto_search.setEnabled(False)
        self.btn_auto_search.setToolTip(
            "从 R/C/L/CPE/W/Ws/Wo 的 15 个种子电路出发，自动邻域扩展、"
            "多起点拟合、BIC/AICc 排名并显示候选（后台运行，可取消）。")
        self.btn_auto_search.clicked.connect(self._start_auto_search)
        auto_buttons.addWidget(self.btn_auto_search, 1)
        self.btn_auto_cancel = QPushButton("Cancel")
        self.btn_auto_cancel.setEnabled(False)
        self.btn_auto_cancel.clicked.connect(self._cancel_auto_search)
        auto_buttons.addWidget(self.btn_auto_cancel)
        ga.addLayout(auto_buttons)

        auto_options = QHBoxLayout()
        self.cb_auto_expand = QCheckBox("Auto neighbor expansion")
        self.cb_auto_expand.setChecked(True)
        self.cb_auto_expand.setToolTip("勾选：种子筛选后，对 BIC 前几名做自动邻域扩展（P3 束搜索）")
        auto_options.addWidget(self.cb_auto_expand)
        self.cb_auto_drt = QCheckBox("DRT τ hints")
        self.cb_auto_drt.setChecked(False)
        self.cb_auto_drt.setToolTip(
            "可选：从默认 DRT 反演的 γ 局部峰额外提供 τ 初值提示（会增加耗时）")
        auto_options.addWidget(self.cb_auto_drt)
        auto_options.addStretch(1)
        ga.addLayout(auto_options)
        self.cb_auto_thorough = QCheckBox("Thorough topology search (more elements, slower)")
        self.cb_auto_thorough.setChecked(False)
        self.cb_auto_thorough.setToolTip(
            "更充分的搜索：max_elements=10、max_parameters=12、3 轮邻域扩展、"
            "最多评估 160 个拓扑、精修 32 起点（标准为 6/10/1 轮/64/16）。"
            "允许 9~10 元件模型，可补上低频右端；后台运行，通常约 1~2 分钟。")
        ga.addWidget(self.cb_auto_thorough)

        self.table_candidates = QTableWidget(0, 5)
        self.table_candidates.setHorizontalHeaderLabels(["#", "Circuit", "BIC", "R²", "p"])
        self.table_candidates.verticalHeader().setVisible(False)
        self.table_candidates.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_candidates.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_candidates.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.table_candidates.setWordWrap(False)
        self.table_candidates.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table_candidates.verticalHeader().setDefaultSectionSize(22)
        self.table_candidates.setMinimumHeight(150)
        self.table_candidates.setMaximumHeight(230)
        self.table_candidates.setColumnWidth(0, 28)
        self.table_candidates.setColumnWidth(1, 175)
        self.table_candidates.setColumnWidth(2, 70)
        self.table_candidates.setColumnWidth(3, 65)
        self.table_candidates.setColumnWidth(4, 25)
        self.table_candidates.cellClicked.connect(self._on_candidate_clicked)
        ga.addWidget(self.table_candidates)

        self.lbl_candidate_detail = QLabel("No automatic candidate selected yet.")
        self.lbl_candidate_detail.setWordWrap(True)
        self.lbl_candidate_detail.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        ga.addWidget(self.lbl_candidate_detail)
        self.btn_export_candidates = QPushButton("💾 Export Candidate Ranking CSV...")
        self.btn_export_candidates.setEnabled(False)
        self.btn_export_candidates.clicked.connect(self._handle_export_candidates)
        ga.addWidget(self.btn_export_candidates)
        self.lbl_report_status = QLabel("Analysis report: not generated yet.")
        self.lbl_report_status.setWordWrap(True)
        self.lbl_report_status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        ga.addWidget(self.lbl_report_status)
        report_buttons = QHBoxLayout()
        self.btn_save_report = QPushButton("💾 Save Analysis Report As...")
        self.btn_save_report.setEnabled(False)
        self.btn_save_report.clicked.connect(self._handle_save_report)
        report_buttons.addWidget(self.btn_save_report, 1)
        self.btn_open_report = QPushButton("📄 Open Report")
        self.btn_open_report.setEnabled(False)
        self.btn_open_report.clicked.connect(self._handle_open_report)
        report_buttons.addWidget(self.btn_open_report)
        ga.addLayout(report_buttons)
        lay.addWidget(grp_auto)

        # ---- 3. 结果
        grp_result = QGroupBox("3. Fit Results")
        gr = QVBoxLayout(grp_result)
        self.lbl_metrics = QLabel("Load data and run a fit.")
        self.lbl_metrics.setWordWrap(True)
        gr.addWidget(self.lbl_metrics)
        self.table_params = QTableWidget(0, 4)
        self.table_params.setHorizontalHeaderLabels(["Parameter", "Value", "Unit", "Std. Error"])
        self.table_params.verticalHeader().setVisible(False)
        self.table_params.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_params.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_params.setMinimumHeight(230)
        self.table_params.horizontalHeader().setStretchLastSection(True)
        self.table_params.setColumnWidth(0, 150)
        self.table_params.setColumnWidth(1, 90)
        self.table_params.setColumnWidth(2, 90)
        gr.addWidget(self.table_params)
        self.btn_export_fit = QPushButton("💾 Export Fit CSV...")
        self.btn_export_fit.setEnabled(False)
        self.btn_export_fit.clicked.connect(self._handle_export)
        gr.addWidget(self.btn_export_fit)
        lay.addWidget(grp_result, 1)

        self._on_model_changed()
        self._update_weighting_hint()

    # ------------------------------------------------------------------ 事件
    def _handle_load(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load EIS Data", "", "Text/CSV Files (*.txt *.csv);;All Files (*)")
        if path:
            self.load_file(path)

    def load_file(self, path) -> bool:
        """读取一条 EIS 谱并清掉旧拟合；返回是否成功。"""
        if self._auto_running:
            self.log_ready.emit("⚠️ 自动建电路搜索仍在运行，请先取消或等待完成。")
            return False
        try:
            eis = read_eis(path)
        except Exception as exc:               # noqa: BLE001 - 读取错误反馈到日志
            self.log_ready.emit(f"❌ EIS 文件读取失败: {exc}")
            return False
        self.freq = np.asarray(eis.freq, dtype=float).copy()
        self.z_exp = np.asarray(eis.z_exp, dtype=complex).copy()
        self.current_filename = os.path.splitext(os.path.basename(str(path)))[0]
        self.current_path = str(path)
        self.fit_result = None
        for note in (eis.notes or []):
            self.log_ready.emit(f"ℹ️ {note}")
        self.lbl_file.setText(os.path.basename(str(path)))
        if len(self.freq) >= 2:
            self.lbl_data.setText(
                f"{len(self.freq)} points · {np.max(self.freq):.4g} – {np.min(self.freq):.4g} Hz")
        else:
            self.lbl_data.setText(f"{len(self.freq)} points")
        self.btn_fit.setEnabled(True)
        self.btn_export_fit.setEnabled(False)
        self._clear_table("")
        self._clear_auto_results("Load done. Click Auto Build to search circuits.")
        self._set_auto_running(False)
        self.plot_panel.set_measurement(self.freq, self.z_exp)
        self.log_ready.emit(
            f"✅ 已加载 EIS 数据: {os.path.basename(str(path))} "
            f"({len(self.freq)} 个点, {np.min(self.freq):.2e}–{np.max(self.freq):.2e} Hz)")
        return True

    def _on_model_changed(self, *_):
        key = self.dd_model.currentData() if hasattr(self, "dd_model") else None
        if isinstance(key, (Element, Series, Parallel)):
            custom = self.dd_model.currentIndex() in self._custom_model_indices
            prefix = "自定义电路" if custom else "扩展预设"
            description = (f"{prefix}（通用 DSL）：{key.formula}\n"
                           f"{len(key.params)} 个拟合参数；Run Circuit Fit 用 fit_network "
                           "自动多起点。（Auto Build 可继续自动扩展其它拓扑）")
        else:
            model = CIRCUIT_MODELS.get(key)
            description = model.description if model else ""
        if hasattr(self, "lbl_model_desc"):
            self.lbl_model_desc.setText(description)
        if hasattr(self, "plot_panel"):
            self.plot_panel.set_circuit(self._schematic_for_model_key(key))
        self._invalidate_fit()

    def _schematic_for_model_key(self, key):
        """把 dd_model 的 data（命名 key 或 CircuitNode）映射为可用于画图的节点。"""
        if isinstance(key, (Element, Series, Parallel)):
            return key
        return _LEGACY_SCHEMATIC.get(key)

    def _circuit_for_builder(self):
        """自定义设置对话框的初始电路：优先当前自动候选，其次是当前模型。"""
        index = self._active_candidate_index
        if (self.search_result is not None and index is not None
                and 0 <= index < len(self.search_result.candidates)):
            candidate = self.search_result.candidates[index]
            if candidate.circuit is not None:
                return candidate.circuit
        return self._schematic_for_model_key(self.dd_model.currentData())

    def _ensure_custom_model_item(self, circuit) -> int:
        """把自定义电路放入模型下拉框（与已有 DSL 项同构时复用），返回索引。"""
        for index in range(self.dd_model.count()):
            data = self.dd_model.itemData(index)
            if (isinstance(data, (Element, Series, Parallel))
                    and data.canonical == circuit.canonical):
                return index
        self.dd_model.addItem(
            f"🧩 自定义电路（{len(circuit.params)} 个参数）", circuit)
        index = self.dd_model.count() - 1
        self._custom_model_indices.add(index)
        self.dd_model.setItemData(index, circuit.formula, Qt.ItemDataRole.ToolTipRole)
        return index

    def _use_custom_circuit(self, circuit, *, fit: bool = True) -> bool:
        """选用用户设置的电路；fit=True 且数据已加载时立即运行 fit_network。"""
        index = self._ensure_custom_model_item(circuit)
        self.dd_model.setCurrentIndex(index)
        self.log_ready.emit(
            f"🧩 已设置自定义电路: {circuit.formula} "
            f"({len(circuit.params)} 个参数)"
        )
        if fit and self.freq is not None:
            return self._run_fit()
        return True

    def _open_circuit_builder(self):
        if self._auto_running:
            self.log_ready.emit("⚠️ 自动建电路搜索仍在运行，请先取消或等待完成。")
            return
        initial = self._circuit_for_builder()
        dialog = CircuitBuilderDialog(self, circuit=initial)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            circuit = dialog.circuit()
        except Exception as exc:               # noqa: BLE001 - 错误反馈到日志
            self.log_ready.emit(f"❌ 自定义电路无效: {exc}")
            return
        self._use_custom_circuit(circuit, fit=True)

    def _on_options_changed(self, *_):
        if hasattr(self, "table_candidates") and not self._auto_running:
            self._clear_auto_results(
                "Weighting / robust option changed. Re-run Auto Build to get matching candidates.")
        self._invalidate_fit()

    def _invalidate_fit(self):
        self._active_candidate_index = None
        self._clear_report_state(
            "Select an automatic candidate to generate its analysis report."
            if getattr(self, "search_result", None) is not None
            else "Analysis report: not generated yet."
        )
        if getattr(self, "fit_result", None) is not None:
            self.fit_result = None
            self._clear_table("")
            self.btn_export_fit.setEnabled(False)
            self.plot_panel.clear_result()
            self.table_candidates.blockSignals(True)
            self.table_candidates.clearSelection()
            self.table_candidates.blockSignals(False)

    def _clear_table(self, metrics_text: str):
        self.table_params.setRowCount(0)
        self.lbl_metrics.setText(metrics_text or "Load data and run a fit.")

    def _run_fit(self) -> bool:
        if self.freq is None or self.z_exp is None:
            QMessageBox.warning(self, "Circuit Fit", "请先加载 EIS 数据。")
            return False
        model_key = self.dd_model.currentData()
        weighting = self.dd_weighting.currentData()
        loss = "soft_l1" if self.cb_robust.isChecked() else "linear"
        self.btn_fit.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if isinstance(model_key, (Element, Series, Parallel)):
                result = fit_network(self.freq, self.z_exp, model_key,
                                     weighting=weighting, loss=loss)
            else:
                result = fit_circuit(self.freq, self.z_exp, model_key=model_key,
                                     weighting=weighting, loss=loss)
        except Exception as exc:               # noqa: BLE001 - 把拟合错误反馈给用户
            self.log_ready.emit(f"❌ 电路拟合失败: {type(exc).__name__}: {exc}")
            QMessageBox.warning(self, "Circuit Fit",
                                f"拟合失败：\n{type(exc).__name__}: {exc}")
            return False
        finally:
            QApplication.restoreOverrideCursor()
            self.btn_fit.setEnabled(True)

        self.fit_result = result
        self.table_candidates.blockSignals(True)
        self.table_candidates.clearSelection()
        self.table_candidates.blockSignals(False)
        if self.search_result is not None:
            self.lbl_candidate_detail.setText(
                "Manual model fit selected. Click a candidate row above to preview an Auto Build result.")
        else:
            self.lbl_candidate_detail.setText(
                "Manual fit selected. Click Auto Build to generate circuits automatically.")
        self._active_candidate_index = None
        self._clear_report_state(
            "Manual fit selected; the analysis report is generated from automatic candidates.")
        self._show_result(result)
        self.plot_panel.set_result(result)
        self.btn_export_fit.setEnabled(True)
        self.log_ready.emit(f"🔌 等效电路拟合完成: {result.model_key}  ({weighting})")
        for line in result.summary_lines():
            self.log_ready.emit(f"   {line}")
        return True

    def _show_result(self, result):
        rows = []
        for spec in result.model.params:
            rows.append((spec.name, result.params[spec.name], spec.unit,
                         result.stderr.get(spec.name)))
        for label, value, unit in result.derived_rows():
            rows.append((label, value, unit, float("nan")))
        self.table_params.setRowCount(len(rows))
        for row, (name, value, unit, err) in enumerate(rows):
            err_text = f"± {err:.3g}" if np.isfinite(err) else "—"
            for column, text in enumerate((name, f"{value:.6g}", unit, err_text)):
                item = QTableWidgetItem(text)
                if column >= 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                self.table_params.setItem(row, column, item)
        self.lbl_metrics.setText(
            f"R2 = {result.r2:.6f} | RMSE = {result.rmse:.4g} Ω | "
            f"rel. RMSE = {result.rmse_rel * 100:.3g}% | chi2/dof = {result.reduced_chi2:.4g}")

    # ------------------------------------------------------------------ 自动建电路
    def _update_weighting_hint(self, *_):
        """Uniform/Proportional 下单看 R² 易被低频大阻抗支配，给用户明确提醒。"""
        if not hasattr(self, "lbl_weighting_hint"):
            return
        key = self.dd_weighting.currentData() if hasattr(self, "dd_weighting") else None
        if key in ("uniform", "proportional"):
            label = WEIGHTINGS.get(key, str(key))
            self.lbl_weighting_hint.setText(
                f"⚠ 当前是 {label} 加权：R² 主要由低频大阻抗点决定，高频小阻抗点的相对误差"
                "可能被掩盖。请同时看 rel. RMSE 与残差图；EIS 通常建议 Modulus (1/|Z|)。"
                "Thorough search 也要在同一 Weighting 下比较。"
            )
            self.lbl_weighting_hint.setVisible(True)
        else:
            self.lbl_weighting_hint.setText("")
            self.lbl_weighting_hint.setVisible(False)

    def _build_auto_config(self) -> CircuitSearchConfig:
        expand = self.cb_auto_expand.isChecked()
        thorough = self.cb_auto_thorough.isChecked()
        return CircuitSearchConfig(
            weighting=self.dd_weighting.currentData(),
            loss="linear",                     # BIC/AICc 只用于 linear 损失
            max_rounds=(3 if thorough else 1) if expand else 0,
            max_elements=10 if thorough else 6,
            max_parameters=12 if thorough else 10,
            beam_width=4 if thorough else 3,
            max_evaluated=160 if thorough else 64,
            finalists=8 if thorough else 5,
            refine_starts=32 if thorough else 16,
            use_drt_hints=self.cb_auto_drt.isChecked(),
        )

    def _set_auto_running(self, running: bool):
        self._auto_running = bool(running)
        self.progress_auto.setVisible(self._auto_running)
        self.btn_auto_search.setEnabled((not self._auto_running) and self.freq is not None)
        self.btn_auto_cancel.setEnabled(self._auto_running)
        for widget in (self.btn_load, self.dd_model, self.dd_weighting, self.cb_robust,
                       self.btn_fit, self.cb_auto_expand, self.cb_auto_drt,
                       self.cb_auto_thorough, self.table_candidates, self.btn_builder):
            widget.setEnabled(not self._auto_running)
        self.btn_export_candidates.setEnabled(
            (not self._auto_running) and self.search_result is not None
            and bool(self.search_result.candidates)
        )
        self._refresh_report_buttons()

    def _refresh_report_buttons(self):
        index = self._active_candidate_index
        has_result = (
            self.search_result is not None and index is not None
            and 0 <= index < len(self.search_result.candidates)
            and self.search_result.candidates[index].result is not None
        )
        self.btn_save_report.setEnabled((not self._auto_running) and has_result)
        self.btn_open_report.setEnabled(
            (not self._auto_running) and has_result
            and bool(self.last_report_path) and os.path.exists(self.last_report_path)
        )

    def _clear_report_state(self, message: str = "Analysis report: not generated yet."):
        self.last_report_path = None
        if hasattr(self, "lbl_report_status"):
            self.lbl_report_status.setText(message)
            self.lbl_report_status.setToolTip("")
            self._refresh_report_buttons()

    def _clear_auto_results(self, message: str = "No automatic candidate selected yet."):
        self.search_result = None
        self._active_candidate_index = None
        self.table_candidates.blockSignals(True)
        self.table_candidates.clearContents()
        self.table_candidates.setRowCount(0)
        self.table_candidates.blockSignals(False)
        self.lbl_candidate_detail.setText(message)
        self.btn_export_candidates.setEnabled(False)
        self._clear_report_state()
        if hasattr(self, "plot_panel"):
            self.plot_panel.set_circuit(
                self._schematic_for_model_key(self.dd_model.currentData()))

    def _start_auto_search(self):
        if self._auto_running:
            return
        if self.freq is None or self.z_exp is None:
            QMessageBox.warning(self, "Auto Circuit Search", "请先加载 EIS 数据。")
            return
        if self.cb_robust.isChecked():
            self.log_ready.emit(
                "ℹ️ Auto Search 使用 linear loss 计算 BIC/AICc；Robust loss 仅作用于手动拟合。")
        try:
            config = self._build_auto_config()
        except Exception as exc:               # noqa: BLE001 - 反馈错误而不启动线程
            self.log_ready.emit(f"❌ 自动建电路配置错误: {exc}")
            QMessageBox.warning(self, "Auto Circuit Search", f"配置错误：{exc}")
            return
        self._clear_auto_results("Searching automatic circuit candidates ...")
        self._set_auto_running(True)
        if self.cb_auto_thorough.isChecked():
            self.lbl_auto_status.setText(
                "Thorough search: more elements / 3 expansion rounds in background ... "
                "(typical 1–2 min; click Cancel to stop)")
        else:
            self.lbl_auto_status.setText(
                "Searching 15 seed circuits + automatic neighbors in background ... "
                "(typical 10–35 s; click Cancel to stop)")
        worker = CircuitSearchWorker(self.freq, self.z_exp, config, parent=self)
        worker.progress.connect(self._on_auto_progress)
        worker.search_done.connect(self._on_auto_search_done)
        worker.failed.connect(self._on_auto_search_failed)
        worker.finished.connect(self._on_auto_worker_finished)
        self.auto_worker = worker
        worker.start()

    def _on_auto_progress(self, message: str):
        self.lbl_auto_status.setText(message)

    def _cancel_auto_search(self):
        worker = self.auto_worker
        if worker is not None and worker.isRunning():
            worker.cancel()
            self.btn_auto_cancel.setEnabled(False)
            self.lbl_auto_status.setText(
                "Cancelling after the current circuit fit ... existing candidates will be kept.")

    def _populate_candidates(self, result: CircuitSearchResult):
        table = self.table_candidates
        table.blockSignals(True)
        table.clearContents()
        table.setRowCount(len(result.candidates))
        for row, candidate in enumerate(result.candidates):
            fit = candidate.result
            bic_text = f"{candidate.bic:.1f}" if np.isfinite(candidate.bic) else "—"
            r2_text = f"{fit.r2:.5f}" if fit is not None and np.isfinite(fit.r2) else "—"
            cells = (str(row + 1), candidate.formula, bic_text, r2_text,
                     str(candidate.n_params))
            tooltip = candidate.summary_line()
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(tooltip)
                table.setItem(row, column, item)
        table.blockSignals(False)
        table.setColumnWidth(0, 28)
        table.setColumnWidth(1, 175)
        table.setColumnWidth(2, 70)
        table.setColumnWidth(3, 65)
        table.setColumnWidth(4, 25)

    def _candidate_details(self, candidate, index: int) -> str:
        if candidate.result is None:
            return (f"#{index + 1} {candidate.formula}\n"
                    f"Fit failed: {candidate.error}")
        fit = candidate.result
        flags = ", ".join(candidate.flags) if candidate.flags else "none"
        return (
            f"#{index + 1} {candidate.formula}\n"
            f"BIC={candidate.bic:.3f} | ΔBIC={candidate.delta_bic:.3f} | "
            f"AICc={candidate.aicc:.3f} | R²={fit.r2:.6f} | "
            f"rel. RMSE={fit.rmse_rel * 100:.3g}%\n"
            f"p={candidate.n_params} | feasible={candidate.feasible} | "
            f"refined={candidate.refined} | origin={candidate.origin}\n"
            f"flags: {flags}"
        )

    def _quality_advice(self, candidate) -> str:
        """把最影响“曲线是否贴合/参数是否可信”的 flags 转成可操作建议。"""
        if candidate.result is None:
            return ""
        fit = candidate.result
        flags = set(candidate.flags)
        notes = []
        if "high_relative_error" in flags or fit.rmse_rel > 0.10:
            notes.append(
                f"相对 RMSE={fit.rmse_rel * 100:.1f}% 偏高：R² 可能被低频大阻抗点抬高，"
                "请同时看相对残差图并比较其它候选")
        if "high_stderr" in flags or "high_correlation" in flags:
            notes.append("参数标准误差/相关性偏高，模型可能过参数化，部分参数不可靠")
        if self.dd_weighting.currentData() != "modulus" and (
                fit.rmse_rel > 0.10 or "high_stderr" in flags or "high_correlation" in flags):
            notes.append("建议 Weighting 改为 Modulus (1/|Z|) 后重新 Auto Build，"
                         "让拟合兼顾高频低阻抗点的相对误差")
        if "residual_structure" in flags:
            notes.append("残差仍有系统结构；可勾选 Thorough topology search 比较更多元件拓扑")
        if "low_frequency_tail_misfit" in flags:
            notes.append("Nyquist 右端（最低频 20% 点）相对残差 RMS >3%，可能缺少串联 C/CPE "
                         "或有限扩散等低频元件；勾选 Thorough topology search 自动扩展更多元件组合")
        return "⚠ " + "；".join(notes) if notes else ""

    def _on_auto_search_done(self, result: CircuitSearchResult):
        self.search_result = result
        self._populate_candidates(result)
        count = len(result.candidates)
        if result.stop_reason == "cancelled":
            self.lbl_auto_status.setText(
                f"Search cancelled — showing {count} completed candidate(s).")
            self.log_ready.emit(
                f"🧠 自动建电路已取消（保留已完成 {count} 个候选，精修 {result.n_refined} 个）。")
        else:
            self.lbl_auto_status.setText(
                f"Done: {count} candidates evaluated ({result.n_evaluated} screened, "
                f"{result.n_refined} refined) · click a row to preview.")
            self.log_ready.emit(
                f"🧠 自动建电路完成：{count} 个候选，精修 {result.n_refined} 个，"
                f"stop={result.stop_reason}")
        advice = self._quality_advice(result.best) if result.best is not None else ""
        if advice:
            self.lbl_auto_status.setText(self.lbl_auto_status.text() + "\n" + advice)
            self.log_ready.emit(advice)
        for line in result.summary_lines(5):
            self.log_ready.emit(f"   {line}")
        if result.candidates:
            self.table_candidates.selectRow(0)
            self._apply_candidate(result.candidates[0], 0)
        else:
            self.lbl_candidate_detail.setText(
                "No candidate was evaluated before cancellation.")

    def _on_auto_search_failed(self, message: str):
        self.log_ready.emit(f"❌ 自动建电路搜索失败: {message}")
        self.lbl_auto_status.setText(f"Auto search failed: {message}")
        QMessageBox.warning(self, "Auto Circuit Search", f"搜索失败：\n{message}")

    def _on_auto_worker_finished(self):
        worker = self.auto_worker
        self.auto_worker = None
        if worker is not None:
            worker.deleteLater()
        self._set_auto_running(False)

    def _on_candidate_clicked(self, row: int, _column: int):
        result = self.search_result
        if result is None or row < 0 or row >= len(result.candidates):
            return
        self._apply_candidate(result.candidates[row], row)

    def _apply_candidate(self, candidate, index: int):
        self.lbl_candidate_detail.setText(self._candidate_details(candidate, index))
        self._active_candidate_index = index
        self.plot_panel.set_circuit(candidate.circuit)
        if candidate.result is None:
            self.fit_result = None
            self._clear_table("Selected candidate failed to fit.")
            self.btn_export_fit.setEnabled(False)
            self.plot_panel.clear_result()
            self._clear_report_state("No analysis report: selected candidate failed to fit.")
            self.log_ready.emit(
                f"⚠️ 自动候选 #{index + 1} 拟合失败: {candidate.error}")
            return
        self.fit_result = candidate.result
        self._show_result(candidate.result)
        self.plot_panel.set_result(candidate.result)
        self.btn_export_fit.setEnabled(True)
        self.log_ready.emit(
            f"🧠 已选择自动候选 #{index + 1}: {candidate.formula} | "
            f"R2={candidate.result.r2:.6f} | BIC={candidate.bic:.3f}")
        self._write_auto_report(index)

    def _default_report_file(self) -> str:
        if self.current_path:
            return default_report_path(self.current_path)
        base = self.current_filename or "EIS"
        return os.path.join(os.getcwd(), f"{base}_EIS_Analysis_Report.html")

    def _source_display_name(self) -> str:
        if self.current_path:
            return os.path.basename(self.current_path)
        return self.current_filename or "(未提供文件名)"

    def _write_auto_report(self, index: int) -> bool:
        if self.search_result is None:
            return False
        target = self._default_report_file()
        try:
            write_fit_report(self.search_result, index, target,
                             source_name=self._source_display_name())
        except Exception as exc:               # noqa: BLE001 - 报告失败反馈到日志，不中断预览
            self.last_report_path = None
            self.lbl_report_status.setText(f"Automatic report failed: {exc}")
            self.lbl_report_status.setToolTip("")
            self._refresh_report_buttons()
            self.log_ready.emit(f"❌ 自动生成分析报告失败: {exc}")
            return False
        self.last_report_path = target
        self.lbl_report_status.setText(
            f"Analysis report: {os.path.basename(target)} (auto-saved)")
        self.lbl_report_status.setToolTip(target)
        self._refresh_report_buttons()
        self.log_ready.emit(f"📝 已生成分析报告: {target}")
        return True

    def _handle_save_report(self):
        index = self._active_candidate_index
        if self.search_result is None or index is None:
            QMessageBox.information(
                self, "Save Analysis Report",
                "请先完成 Auto Build 并选择一个候选，再保存分析报告。")
            return
        candidate = self.search_result.candidates[index]
        if candidate.result is None:
            QMessageBox.information(self, "Save Analysis Report",
                                    "所选候选拟合失败，没有可写的分析报告。")
            return
        default_name = self.last_report_path or self._default_report_file()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Analysis Report", default_name,
            "HTML Files (*.html);;All Files (*)")
        if not path:
            return
        try:
            write_fit_report(self.search_result, index, path,
                             source_name=self._source_display_name())
        except Exception as exc:               # noqa: BLE001 - 落盘错误反馈到日志/弹窗
            self.log_ready.emit(f"❌ 保存分析报告失败: {exc}")
            QMessageBox.warning(self, "Save Analysis Report", f"保存失败：{exc}")
            return
        self.last_report_path = path
        self.lbl_report_status.setText(
            f"Analysis report: {os.path.basename(path)} (saved)")
        self.lbl_report_status.setToolTip(path)
        self._refresh_report_buttons()
        self.log_ready.emit(f"📝 已保存分析报告: {path}")

    def _handle_open_report(self):
        path = self.last_report_path
        if not path or not os.path.exists(path):
            QMessageBox.information(self, "Open Analysis Report",
                                    "尚未生成分析报告；请先完成 Auto Build。")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(path))):
            self.log_ready.emit(f"⚠️ 无法用系统浏览器打开分析报告: {path}")

    def _handle_export_candidates(self):
        if self.search_result is None or not self.search_result.candidates:
            QMessageBox.information(self, "Export Candidates", "请先完成一次 Auto Build 搜索。")
            return
        default_name = os.path.join(
            os.getcwd(), f"{self.current_filename}_CircuitCandidates.csv")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Candidate Ranking", default_name,
            "CSV Files (*.csv);;All Files (*)")
        if not path:
            return
        try:
            export_search_candidates(self.search_result, path)
        except Exception as exc:               # noqa: BLE001 - 落盘错误反馈到日志/弹窗
            self.log_ready.emit(f"❌ 导出候选排名失败: {exc}")
            QMessageBox.warning(self, "Export Candidates", f"导出失败：{exc}")
            return
        self.log_ready.emit(f"💾 已导出候选排名: {path}")

    def shutdown(self):
        """主窗口关闭时调用：请求协作式取消并等待后台搜索线程退出。"""
        worker = self.auto_worker
        if worker is not None:
            if worker.isRunning():
                worker.cancel()
                worker.wait(10000)
            self.auto_worker = None

    def _handle_export(self):
        if self.fit_result is None:
            QMessageBox.information(self, "Export Fit", "请先完成一次电路拟合。")
            return
        default_name = os.path.join(os.getcwd(), f"{self.current_filename}_CircuitFit.csv")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Fit CSV", default_name, "CSV Files (*.csv);;All Files (*)")
        if not path:
            return
        try:
            export_fit_curve(self.fit_result, path)
        except Exception as exc:               # noqa: BLE001 - 落盘错误反馈到日志/弹窗
            self.log_ready.emit(f"❌ 导出拟合结果失败: {exc}")
            QMessageBox.warning(self, "Export Fit", f"导出失败：{exc}")
            return
        self.log_ready.emit(f"💾 已导出拟合曲线: {path}")
