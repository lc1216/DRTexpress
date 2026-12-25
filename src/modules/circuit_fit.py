# src/modules/circuit_fit.py
"""EIS 等效电路拟合模块（独立页面）。

功能：
* 加载一条 EIS 谱（走统一读取层 `core.io.read_eis`）；
* 选择等效电路模型（R(RC)（默认，图示电路）/ R(RQ) / R(RQ)(RQ) / R(RQ)W）、
  加权方式与是否稳健损失；
* 用 `core.circuit_fit.fit_circuit` 做复数非线性最小二乘拟合；
* 右侧显示实测 + 拟合 Nyquist、Bode（|Z| 与相位）与相对残差；
* 左侧列出参数、标准误差、派生量（RQ 支路的 CPE Q、特征频率 f0）与拟合优度；
* 可将逐频点拟合曲线导出为 CSV。
"""

from __future__ import annotations

import logging
import os

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from core.circuit_fit import (
    CIRCUIT_MODELS, CIRCUIT_MODEL_CHOICES, DEFAULT_MODEL_KEY, DEFAULT_WEIGHTING, WEIGHTINGS,
    export_fit_curve, fit_circuit,
)
from core.io import read_eis

_LOGGER = logging.getLogger(__name__)


class CircuitPlotPanel(QWidget):
    """右侧绘图区：Nyquist / Bode / 残差三个视图 + 空状态占位。"""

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
                    linewidth=1.8, label=f"Fit: {result.model_key}")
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


class ModCircuitFit(QWidget):
    """EIS 等效电路拟合页面。"""

    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.freq = None
        self.z_exp = None
        self.fit_result = None
        self.current_filename = ""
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
        self.lbl_model_desc = QLabel("")
        self.lbl_model_desc.setWordWrap(True)
        self.lbl_model_desc.setStyleSheet("color: #4B5563;")
        gm.addWidget(self.lbl_model_desc)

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

    # ------------------------------------------------------------------ 事件
    def _handle_load(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load EIS Data", "", "Text/CSV Files (*.txt *.csv);;All Files (*)")
        if path:
            self.load_file(path)

    def load_file(self, path) -> bool:
        """读取一条 EIS 谱并清掉旧拟合；返回是否成功。"""
        try:
            eis = read_eis(path)
        except Exception as exc:               # noqa: BLE001 - 读取错误反馈到日志
            self.log_ready.emit(f"❌ EIS 文件读取失败: {exc}")
            return False
        self.freq = np.asarray(eis.freq, dtype=float).copy()
        self.z_exp = np.asarray(eis.z_exp, dtype=complex).copy()
        self.current_filename = os.path.splitext(os.path.basename(str(path)))[0]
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
        self.plot_panel.set_measurement(self.freq, self.z_exp)
        self.log_ready.emit(
            f"✅ 已加载 EIS 数据: {os.path.basename(str(path))} "
            f"({len(self.freq)} 个点, {np.min(self.freq):.2e}–{np.max(self.freq):.2e} Hz)")
        return True

    def _on_model_changed(self, *_):
        key = self.dd_model.currentData() if hasattr(self, "dd_model") else None
        model = CIRCUIT_MODELS.get(key)
        if hasattr(self, "lbl_model_desc"):
            self.lbl_model_desc.setText(model.description if model else "")
        self._invalidate_fit()

    def _on_options_changed(self, *_):
        self._invalidate_fit()

    def _invalidate_fit(self):
        if getattr(self, "fit_result", None) is not None:
            self.fit_result = None
            self._clear_table("")
            self.btn_export_fit.setEnabled(False)
            self.plot_panel.clear_result()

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
