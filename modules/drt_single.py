# modules/drt_single.py
import os
import pathlib
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import (QWidget, QFileDialog, QHBoxLayout, QVBoxLayout, 
                             QMessageBox, QDialog, QCheckBox, QPushButton, 
                             QLabel, QGroupBox, QRadioButton)
from PyQt6.QtCore import pyqtSignal
from core.models import DRTDataState
from core.config import DRTConfig
from core.io import read_eis
from core.math_engine import MIN_FREQ_POINTS
from core.workers import GlobalInversionWorker, PeakDeconvWorker, KKWorker, RobustnessWorker
from modules.components import ControlPanel, PlotPanel

DIALOG_QSS = """
QDialog {
    background-color: #F8FAFC;
}
QGroupBox {
    font-weight: bold;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    background-color: #FFFFFF;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    color: #1E293B;
}
QCheckBox {
    font-size: 13px;
    color: #1E293B;
    spacing: 8px;
    padding: 2px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1.5px solid #64748B;
    border-radius: 3px;
    background-color: #FFFFFF;
}
QCheckBox::indicator:hover {
    border-color: #10B981;
}
QCheckBox::indicator:checked {
    background-color: #10B981;
    border: 1.5px solid #059669;
}
QRadioButton {
    font-size: 12px;
    color: #1E293B;
    spacing: 6px;
}
QRadioButton::indicator {
    width: 15px;
    height: 15px;
}
QRadioButton::indicator:checked {
    background-color: #10B981;
    border: 2px solid #059669;
    border-radius: 7px;
}
QPushButton {
    padding: 5px 12px;
    border-radius: 4px;
    font-weight: 500;
}
"""

class ExportSelectionDialog(QDialog):
    """独立文件多选导出交互对话框"""
    def __init__(self, parent=None, has_peaks=False, has_kk=False):
        super().__init__(parent)
        self.setWindowTitle("Export Data Files - Multi-Selection")
        self.setMinimumWidth(400)
        self.setStyleSheet(DIALOG_QSS)
        self._init_ui(has_peaks, has_kk)

    def _init_ui(self, has_peaks, has_kk):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        lbl_title = QLabel("<b>Select which individual files to export:</b>")
        lbl_title.setStyleSheet("font-size: 13px; color: #0F172A;")
        layout.addWidget(lbl_title)

        grp_files = QGroupBox("Target Data Files")
        lay_files = QVBoxLayout(grp_files)
        lay_files.setSpacing(10)

        self.chk_drt = QCheckBox("1. DRT and Deconvoluted Peaks (*_DRT_Peaks.txt)")
        self.chk_drt.setChecked(True)
        lay_files.addWidget(self.chk_drt)

        self.chk_ecm = QCheckBox("2. Equivalent Circuit Parameters (*_ECM_Model.txt)")
        self.chk_ecm.setChecked(True)
        lay_files.addWidget(self.chk_ecm)

        self.chk_kk = QCheckBox("3. Kramers-Kronig Residuals (*_KK_Residuals.txt)")
        self.chk_kk.setChecked(has_kk)
        self.chk_kk.setEnabled(has_kk)
        if not has_kk:
            self.chk_kk.setToolTip("Please run K-K Check first to generate this dataset.")
        lay_files.addWidget(self.chk_kk)

        self.chk_eis = QCheckBox("4. Raw and Fitted EIS Spectrum (*_EIS_Fit.txt)")
        self.chk_eis.setChecked(True)
        lay_files.addWidget(self.chk_eis)

        self.chk_cfg = QCheckBox("5. Configuration Parameters (*_Parameters.txt)")
        self.chk_cfg.setChecked(True)
        lay_files.addWidget(self.chk_cfg)

        layout.addWidget(grp_files)

        grp_fmt = QGroupBox("Output File Format")
        lay_fmt = QHBoxLayout(grp_fmt)
        lay_fmt.setSpacing(15)
        self.rb_txt = QRadioButton("Origin Tab-Delimited (.txt)")
        self.rb_csv = QRadioButton("Standard CSV (.csv)")
        self.rb_txt.setChecked(True)
        lay_fmt.addWidget(self.rb_txt)
        lay_fmt.addWidget(self.rb_csv)
        layout.addWidget(grp_fmt)

        hb_btn = QHBoxLayout()
        self.btn_all = QPushButton("Select All")
        self.btn_all.setStyleSheet("background-color: #E2E8F0; color: #1E293B;")
        self.btn_all.clicked.connect(self._select_all)
        hb_btn.addWidget(self.btn_all)
        hb_btn.addStretch()

        self.btn_ok = QPushButton("Choose Folder and Export")
        self.btn_ok.setStyleSheet("background-color: #10B981; color: white; font-weight: bold; padding: 6px 14px;")
        self.btn_ok.clicked.connect(self.accept)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setStyleSheet("background-color: #E2E8F0; color: #475569;")
        self.btn_cancel.clicked.connect(self.reject)

        hb_btn.addWidget(self.btn_ok)
        hb_btn.addWidget(self.btn_cancel)
        layout.addLayout(hb_btn)

    def _select_all(self):
        self.chk_drt.setChecked(True)
        self.chk_ecm.setChecked(True)
        if self.chk_kk.isEnabled():
            self.chk_kk.setChecked(True)
        self.chk_eis.setChecked(True)
        self.chk_cfg.setChecked(True)

    def get_selected_options(self) -> dict:
        return {
            'drt': self.chk_drt.isChecked(),
            'ecm': self.chk_ecm.isChecked(),
            'kk': self.chk_kk.isChecked(),
            'eis': self.chk_eis.isChecked(),
            'cfg': self.chk_cfg.isChecked(),
            'is_csv': self.rb_csv.isChecked()
        }


class ModDrtSingle(QWidget):
    """单谱分析中枢：负责单谱反演、分峰、K-K检验、ECM看板展示及模块化独立文件选择导出"""
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.data_state = DRTDataState()
        self.raw_freq = None
        self.raw_Z = None
        self.worker = None
        self.peak_worker = None
        self.kk_worker = None
        self.robustness_worker = None
        self.plot_panel = PlotPanel()
        self.current_filename = "EIS_Data"
        self._init_ui()

    def _init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        self.ctrl_panel = ControlPanel()
        main_layout.addWidget(self.ctrl_panel)

        self.ctrl_panel.load_requested.connect(self._handle_data_load)
        self.ctrl_panel.trim_requested.connect(self._handle_freq_trim)
        self.ctrl_panel.run_inversion_requested.connect(self._start_inversion)
        self.ctrl_panel.run_peak_requested.connect(self._start_peak_deconv)
        self.ctrl_panel.run_kk_requested.connect(self._start_kk_check)
        self.ctrl_panel.export_custom_requested.connect(self._open_export_dialog)
        self.ctrl_panel.export_figure_requested.connect(self._export_current_figure)
        self.ctrl_panel.assess_robustness_requested.connect(self._assess_robustness)
        # 预设套用结果（成功或界面表达不出来的提示）直接进平台日志
        self.ctrl_panel.preset_applied.connect(
            lambda message: self.log_ready.emit(message) if message else None)
        self.ctrl_panel.export_all_requested.connect(self._export_all_figures)
        self.ctrl_panel.axis_update_requested.connect(self._refresh_plot)
        self.plot_panel.dd_view.currentTextChanged.connect(self._refresh_plot)
        self.plot_panel.peaks_interacted.connect(self._handle_peaks_interacted)

    def _handle_peaks_interacted(self, taus: list):
        self.ctrl_panel.sync_peak_params_from_ui(taus)
        self.log_ready.emit(f"🖐️ 峰位更新: 共 {len(taus)} 个峰，中心时间常数: " + 
                            ", ".join([f"{t:.2e}s" for t in taus]))

    # ------------------------------------------------------------ 任务状态
    def _running_workers(self):
        return [worker for worker in (self.worker, self.peak_worker, self.kk_worker,
                                      self.robustness_worker)
                if worker is not None and worker.isRunning()]

    def _is_busy(self) -> bool:
        """是否有后台计算在跑。

        多个 QThread 共用同一个 `data_state`：反演/分峰/KK/稳健性任一在运行时
        不允许再启动另一个，也不允许加载或裁剪数据（迟到的结果会按旧数据覆盖新数据）。
        """
        return bool(self._running_workers())

    def _begin_task(self) -> bool:
        if self._is_busy():
            self.log_ready.emit("⏳ 上一个计算尚未完成，请等待其结束后再试。")
            return False
        self.ctrl_panel.enable_processing(False)
        self.ctrl_panel.enable_post_processing(False)
        return True

    def _finish_task(self) -> None:
        """后台任务结束（成功/失败/取消）后的统一交还：按钮按现有数据状态恢复。"""
        self.ctrl_panel.enable_processing(True)
        state = self.data_state
        ready = state.gamma is not None or state.kk_result is not None
        self.ctrl_panel.enable_post_processing(bool(ready))

    def _invalidate_derived(self) -> None:
        """基线结果变了（新反演 / 换数据 / 裁剪）：清掉按旧结果算出的派生输出。"""
        self.data_state.gamma_peaks = None
        self.data_state.gamma_peak_sum = None
        self.data_state.peak_params = None
        self.data_state.robustness = None
        self.data_state.kk_fit_residual = None
        self.plot_panel.interactive_peaks = []

    def _handle_data_load(self):
        if self._is_busy():
            self.log_ready.emit("⏳ 计算进行中，暂不能加载新数据（请等待当前任务结束）。")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load EIS Data", "", "Text/CSV Files (*.txt *.csv);;All Files (*)"
        )
        if not file_path: 
            return
            
        try:
            eis = read_eis(file_path)
            for note in eis.notes:
                self.log_ready.emit(f"ℹ️ {note}")

            f_vec = eis.freq
            Z = eis.z_exp

            self.raw_freq = f_vec.copy()
            self.raw_Z = Z.copy()

            self.data_state.clear_results()
            self.data_state.robustness = None
            self.plot_panel.interactive_peaks = []
            self.data_state.freq = f_vec
            self.data_state.Z_exp = Z
            self.current_filename = os.path.splitext(os.path.basename(file_path))[0]
            
            self.ctrl_panel.update_freq_range(float(np.min(f_vec)), float(np.max(f_vec)))

            self.log_ready.emit(f"✅ 成功加载单谱: {os.path.basename(file_path)} ({len(f_vec)} 个点, {np.min(f_vec):.2e}Hz ~ {np.max(f_vec):.2e}Hz)")
            self.ctrl_panel.enable_processing(True)
            self.ctrl_panel.enable_post_processing(False)
            self.plot_panel.dd_view.setCurrentText('Nyquist Plot (EIS Data)')
            self._refresh_plot()
            
        except Exception as e:
            self.log_ready.emit(f"❌ 文件读取崩溃: {str(e)}")

    def _handle_freq_trim(self, f_min: float, f_max: float):
        if self._is_busy():
            self.log_ready.emit("⏳ 计算进行中，暂不能裁剪频段（请等待当前任务结束）。")
            return
        if self.raw_freq is None or self.raw_Z is None:
            QMessageBox.warning(self, "Warning", "请先加载原始 EIS 数据！")
            return

        mask = (self.raw_freq >= f_min) & (self.raw_freq <= f_max)
        if np.sum(mask) < MIN_FREQ_POINTS:
            QMessageBox.critical(
                self, "Trim Error",
                f"裁剪后有效点数少于 {MIN_FREQ_POINTS} 个，截断范围过于严苛！"
            )
            return

        self.data_state.clear_results()
        self.plot_panel.interactive_peaks = []
        self.data_state.freq = self.raw_freq[mask]
        self.data_state.Z_exp = self.raw_Z[mask]

        self.log_ready.emit(f"✂️ 频段裁剪完成: 保留 {len(self.data_state.freq)}/{len(self.raw_freq)} 个频点 ({f_min:.2e}Hz ~ {f_max:.2e}Hz)")
        self.ctrl_panel.enable_processing(True)
        self.ctrl_panel.enable_post_processing(False)
        self._refresh_plot()

    def _start_inversion(self, config: DRTConfig):
        if not self._begin_task():
            return
        self.worker = GlobalInversionWorker(self.data_state, config)
        self.worker.log_msg.connect(self.log_ready.emit)
        self.worker.error.connect(self.log_ready.emit)
        self.worker.result_ready.connect(self._handle_inversion_result)
        self.worker.work_done.connect(self._finish_task)
        self.worker.start()

    def _handle_inversion_result(self, result):
        """接收 DRTResult（唯一引擎的产出）。"""
        # 旧的峰形/稳健性/拟合残差都是按旧 γ 算的，新反演一来必须失效
        self._invalidate_derived()
        self.data_state.tau_vec = result.tau
        self.data_state.gamma = result.gamma
        self.data_state.gamma_lower = result.gamma_lower
        self.data_state.gamma_upper = result.gamma_upper
        self.data_state.Z_fit = result.z_fit
        self.data_state.R_inf = result.R_inf
        self.data_state.L_0 = result.L_0
        self.data_state.C_0 = result.C_0
        self.data_state.quality = dict(result.diagnostics)
        self.data_state.peaks = dict(result.peaks)

        self.ctrl_panel.enable_post_processing(True)
        self.plot_panel.dd_view.setCurrentText('Relaxation Time (DRT)')
        self._refresh_plot()


    def _start_peak_deconv(self):
        if self.data_state.gamma is None:
            self.log_ready.emit("❌ 无法分峰：请先执行 2. Run Global Inversion 获取 DRT 曲线。")
            return
        if not self._begin_task():
            return

        num_peaks = self.ctrl_panel.spin_peaks.value()
        mode = self.ctrl_panel.dd_peak_mode.currentText()
        manual_str = self.ctrl_panel.edit_manual_tau.text().strip() if hasattr(self.ctrl_panel, 'edit_manual_tau') else ""
        
        self.peak_worker = PeakDeconvWorker(self.data_state, num_peaks, mode, manual_str,
                                            config=self.ctrl_panel.get_config())
        self.peak_worker.log_msg.connect(self.log_ready.emit)
        self.peak_worker.error.connect(self.log_ready.emit)
        self.peak_worker.result_ready.connect(self._handle_peak_result)
        self.peak_worker.work_done.connect(self._finish_task)
        self.peak_worker.start()

    def _handle_peak_result(self, res):
        self.data_state.gamma_peaks = res['gamma_peaks']
        self.data_state.gamma_peak_sum = res['gamma_peak_sum']
        self.data_state.peak_params = res['peak_params']
        
        self.plot_panel.interactive_peaks = [list(p) for p in res['peak_params']]
        self.plot_panel.dd_view.setCurrentText('Peak Deconvolution')
        self._refresh_plot()

    def _start_kk_check(self):
        """Lin-KK 依从性检验：只需要实测谱，不再要求先完成反演。"""
        if self.data_state.Z_exp is None:
            self.log_ready.emit("❌ 无法检验：请先加载 EIS 数据。")
            return
        if not self._begin_task():
            return
        self.kk_worker = KKWorker(self.data_state, config=self.ctrl_panel.get_config())
        self.kk_worker.log_msg.connect(self.log_ready.emit)
        self.kk_worker.error.connect(self.log_ready.emit)
        self.kk_worker.result_ready.connect(self._handle_kk_result)
        self.kk_worker.work_done.connect(self._finish_task)
        self.kk_worker.start()

    def _handle_kk_result(self, payload):
        self.data_state.kk_result = payload.get('kk')
        self.data_state.kk_fit_residual = payload.get('fit_residual')
        # 把"过不过、最差点在哪、是否有系统性趋势"直接写进日志，而不是只画一条曲线
        conclusion = getattr(self.data_state.kk_result, "recommendation", "")
        if conclusion:
            self.log_ready.emit(f"K-K 结论: {conclusion}")
        self.plot_panel.dd_view.setCurrentText('K-K Validation Residuals')
        self._refresh_plot()

    def _available_figure_views(self):
        """当前数据能画出哪些视图（缺数据的跳过，避免导出空图）。"""
        state = self.data_state
        views = []
        if state.freq is not None and state.Z_exp is not None:
            views.append(("1_nyquist", 'Nyquist Plot (EIS Data)'))
            views.append(("2_bode_mag", 'Bode Plot (Mag)'))
        if state.gamma is not None and state.tau_vec is not None:
            views.append(("3_drt", 'Relaxation Time (DRT)'))
        if state.gamma_peaks is not None and len(state.gamma_peaks) > 0:
            views.append(("4_peaks", 'Peak Deconvolution'))
        if state.kk_result is not None:
            views.append(("5_kk_residuals", 'K-K Validation Residuals'))
        return views

    def _export_all_figures(self):
        """把各视图导出为一套矢量图（SVG），用于投稿/报告附图。"""
        views = self._available_figure_views()
        if not views:
            self.log_ready.emit("⚠️ 没有可导出的图：请先加载数据并执行反演。")
            return []

        target_dir = QFileDialog.getExistingDirectory(self, "Select Export Directory", os.getcwd())
        if not target_dir:
            return []

        original_view = self.plot_panel.dd_view.currentText()
        base = self.current_filename or "DRT"
        written, skipped = [], []

        for suffix, view in views:
            try:
                self.plot_panel.dd_view.setCurrentText(view)
                self._refresh_plot()
                path = os.path.join(target_dir, f"{base}_{suffix}.svg")
                self.plot_panel.canvas.figure.savefig(path, bbox_inches="tight")
                written.append(pathlib.Path(path))
            except Exception as exc:
                skipped.append(f"{view}({type(exc).__name__})")

        self.plot_panel.dd_view.setCurrentText(original_view)
        self._refresh_plot()

        if skipped:
            self.log_ready.emit("⚠️ 跳过 " + "、".join(skipped))
        self.log_ready.emit(f"✅ 已导出 {len(written)} 张矢量图到 {target_dir}")
        return written

    def _assess_robustness(self):
        """启动峰稳健性评估（在 worker 线程里跑，界面不冻结）。"""
        if self.data_state.freq is None or self.data_state.Z_exp is None:
            QMessageBox.warning(self, "Warning", "请先加载实测谱数据！")
            return
        if not self._begin_task():
            return
        self.robustness_worker = RobustnessWorker(self.data_state, self.ctrl_panel.get_config())
        self.robustness_worker.log_msg.connect(self.log_ready.emit)
        self.robustness_worker.error.connect(self.log_ready.emit)
        self.robustness_worker.result_ready.connect(self._handle_robustness_result)
        self.robustness_worker.work_done.connect(self._finish_task)
        self.robustness_worker.start()

    def _handle_robustness_result(self, report):
        self.data_state.robustness = report
        self.log_ready.emit(
            f"✅ 峰稳健性评估完成：稳健 {len(report.robust_peaks())} 个 / "
            f"非稳健 {len(report.fragile_peaks())} 个（见上方日志）"
        )

    def _export_current_figure(self):
        """把当前画布导出为矢量图（SVG/PDF）或高分辨率位图（PNG）。

        投稿与报告通常要矢量图；matplotlib 直接 savefig 即可，不需要重新绘图。
        """
        default_name = f"{self.current_filename or 'DRT'}_figure.png"
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Current Figure",
            os.path.join(os.getcwd(), default_name),
            "Vector SVG (*.svg);;Vector PDF (*.pdf);;PNG 600dpi (*.png);;All Files (*)",
        )
        if not path:
            return
        try:
            dpi = 600 if path.lower().endswith(".png") else 300
            self.plot_panel.canvas.figure.savefig(path, dpi=dpi, bbox_inches="tight")
            self.log_ready.emit(f"✅ 当前图像已导出: {os.path.basename(path)}（{selected_filter}）")
        except Exception as exc:
            self.log_ready.emit(f"❌ 图像导出失败: {type(exc).__name__}: {exc}")

    def _open_export_dialog(self):
        """打开多文件选择导出对话框，独立输出各模块数据并保存分峰配置"""
        if self.data_state.gamma is None or self.data_state.tau_vec is None:
            QMessageBox.warning(self, "Warning", "请先执行 2. Run Global Inversion 获取反演数据！")
            return

        has_peaks = self.data_state.gamma_peaks is not None and len(self.data_state.gamma_peaks) > 0
        has_kk = self.data_state.kk_result is not None

        dlg = ExportSelectionDialog(self, has_peaks=has_peaks, has_kk=has_kk)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        opts = dlg.get_selected_options()
        if not any([opts['drt'], opts['ecm'], opts['kk'], opts['eis'], opts['cfg']]):
            QMessageBox.information(self, "Notice", "未勾选任何导出文件项。")
            return

        target_dir = QFileDialog.getExistingDirectory(self, "Select Export Directory", os.getcwd())
        if not target_dir:
            return

        ext = ".csv" if opts['is_csv'] else ".txt"
        sep = "," if opts['is_csv'] else "\t"
        base_name = self.current_filename
        exported_files = []

        try:
            # 1. 导出 DRT & 分峰独立文件
            if opts['drt']:
                tau = self.data_state.tau_vec
                drt_dict = {
                    'Tau_s': tau,
                    'Log_Tau': np.log10(tau),
                    'Freq_Hz': 1.0 / (2.0 * np.pi * tau),
                    'Gamma_DRT_Exp': self.data_state.gamma
                }
                if self.data_state.gamma_lower is not None and not np.array_equal(self.data_state.gamma_lower, self.data_state.gamma):
                    drt_dict['Gamma_Lower'] = self.data_state.gamma_lower
                    drt_dict['Gamma_Upper'] = self.data_state.gamma_upper

                if has_peaks:
                    drt_dict['Gamma_Peak_Sum'] = self.data_state.gamma_peak_sum
                    for i in range(self.data_state.gamma_peaks.shape[1]):
                        drt_dict[f'Peak_{i+1}'] = self.data_state.gamma_peaks[:, i]

                fp_drt = os.path.join(target_dir, f"{base_name}_DRT_Peaks{ext}")
                pd.DataFrame(drt_dict).to_csv(fp_drt, sep=sep, index=False, float_format='%.8e')
                exported_files.append(os.path.basename(fp_drt))

            # 2. 导出 ECM 等效电路独立文件
            if opts['ecm']:
                ecm_records = []
                r_inf = getattr(self.data_state, 'R_inf', 0.0)
                l_0 = getattr(self.data_state, 'L_0', 0.0)
                c_0 = getattr(self.data_state, 'C_0', None)

                if l_0 > 1e-12:
                    ecm_records.append({'Element': 'L0', 'Value': l_0, 'Unit': 'H', 'Description': f'{l_0*1e6:.4f} uH (Parasitic Inductance)'})
                ecm_records.append({'Element': 'Rs', 'Value': r_inf, 'Unit': 'Ohm', 'Description': 'Ohmic / Bulk Solution Resistance'})
                
                if has_peaks:
                    d_ln_tau = np.log(self.data_state.tau_vec[1]) - np.log(self.data_state.tau_vec[0])
                    for i, p in enumerate(self.data_state.peak_params):
                        tau_c = np.exp(p[1])
                        freq_c = 1.0 / (2.0 * np.pi * tau_c)
                        r_k = float(np.sum(self.data_state.gamma_peaks[:, i]) * d_ln_tau)
                        c_k = float(tau_c / r_k) if r_k > 1e-6 else 0.0
                        ecm_records.append({'Element': f'R_{i+1}', 'Value': r_k, 'Unit': 'Ohm', 'Description': f'Parallel Resistor (Branch #{i+1}, f0={freq_c:.2e}Hz)'})
                        ecm_records.append({'Element': f'C_{i+1}', 'Value': c_k, 'Unit': 'F', 'Description': f'Parallel Capacitor (Branch #{i+1}, tau={tau_c:.2e}s)'})

                if c_0 is not None:
                    ecm_records.append({'Element': 'C0', 'Value': c_0, 'Unit': 'F', 'Description': 'Serial Capacitor (Double-layer / Warburg limit)'})

                fp_ecm = os.path.join(target_dir, f"{base_name}_ECM_Model{ext}")
                pd.DataFrame(ecm_records).to_csv(fp_ecm, sep=sep, index=False, float_format='%.8e')
                exported_files.append(os.path.basename(fp_ecm))

            # 3. 导出 Lin-KK 验证残差独立文件（含检验结论与判据模型）
            if opts['kk'] and has_kk:
                kk = self.data_state.kk_result
                kk_df = pd.DataFrame({
                    'Frequency_Hz': kk.freq,
                    'Re_Error_Percent': kk.relative_re,
                    'Im_Error_Percent': kk.relative_im,
                    'Delta_Re_Ohm': kk.residual_re,
                    'Delta_Im_Ohm': kk.residual_im,
                    'Z_Re_KK_Ohm': np.real(kk.z_kk),
                    'Z_Im_KK_Ohm': np.imag(kk.z_kk),
                })
                fp_kk = os.path.join(target_dir, f"{base_name}_KK_Residuals{ext}")
                with open(fp_kk, 'w', encoding='utf-8') as handle:
                    handle.write(f"# Lin-KK verdict: {'PASS' if kk.is_compliant else 'FAIL'}\n")
                    handle.write(f"# tolerance = {kk.tolerance:g} % (relative residual RMS)\n")
                    handle.write(f"# rms_residual = {kk.rms_residual:.6g} %   max_residual = {kk.max_residual:.6g} %\n")
                    handle.write(
                        f"# model = R0 + sum_k Rk/(1+j*w*tau_k) + j*w*L : R0 = {kk.R_0:.6g} Ohm, "
                        f"L = {kk.L:.6g} H, elements = {kk.n_elements}, points = {kk.n_points}\n"
                    )
                kk_df.to_csv(fp_kk, sep=sep, index=False, float_format='%.8e', mode='a')
                exported_files.append(os.path.basename(fp_kk))

            # 4. 导出基础 EIS 拟合独立文件
            if opts['eis']:
                eis_df = pd.DataFrame({
                    'Freq_Hz': self.data_state.freq,
                    'Z_Re_Exp': np.real(self.data_state.Z_exp),
                    'Z_Im_Exp': np.imag(self.data_state.Z_exp),
                    'Neg_Z_Im_Exp': -np.imag(self.data_state.Z_exp),
                    'Z_Re_Fit': np.real(self.data_state.Z_fit) if self.data_state.Z_fit is not None else np.nan,
                    'Z_Im_Fit': np.imag(self.data_state.Z_fit) if self.data_state.Z_fit is not None else np.nan,
                    'Neg_Z_Im_Fit': -np.imag(self.data_state.Z_fit) if self.data_state.Z_fit is not None else np.nan
                })
                fp_eis = os.path.join(target_dir, f"{base_name}_EIS_Fit{ext}")
                eis_df.to_csv(fp_eis, sep=sep, index=False, float_format='%.8e')
                exported_files.append(os.path.basename(fp_eis))

            # 5. 导出配置规格独立文本 (含完备分峰峰位与峰数继承信息)
            # 5. 导出配置模板（唯一 schema：含模型开关、频段与锁定的分峰初值）
            if opts['cfg']:
                config = self.ctrl_panel.get_config()
                if has_peaks and self.data_state.peak_params is not None:
                    config = config.replace(
                        peak_deconv_enabled=True,
                        peak_tau_positions=tuple(
                            float(np.exp(p[1])) for p in self.data_state.peak_params
                        ),
                    )
                fp_cfg = os.path.join(target_dir, f"{base_name}_Parameters.txt")
                config.to_file(fp_cfg)
                exported_files.append(os.path.basename(fp_cfg))

            self.log_ready.emit(f"✅ 成功导出 {len(exported_files)} 个独立数据文件至: {target_dir}")
            QMessageBox.information(
                self, "Export Success", 
                "已成功导出以下独立数据文件（可直接拖入 Origin 作图）：\n\n• " + "\n• ".join(exported_files)
            )

        except Exception as e:
            self.log_ready.emit(f"❌ 导出过程异常: {str(e)}")
            QMessageBox.critical(self, "Export Error", f"导出失败: {str(e)}")

    def _refresh_plot(self):
        view_mode = self.plot_panel.dd_view.currentText()
        if view_mode == 'Equivalent Circuit (ECM Parameters)':
            self._render_single_ecm_dashboard()
        else:
            self.plot_panel.update_plot(
                self.data_state, 
                view_mode, 
                self.ctrl_panel.get_axis_config()
            )

    def _render_single_ecm_dashboard(self):
        """在右侧预览区以卡片面板形式直观展示当前单谱的等效电路模型参数（自适应排版）"""
        ax = self.plot_panel.ax
        ax.clear()
        ax.set_box_aspect(None)
        
        if hasattr(self.plot_panel, 'lbl_interactive_hint'):
            self.plot_panel.lbl_interactive_hint.setVisible(False)

        if not self.data_state.is_loaded() or self.data_state.gamma is None:
            ax.text(0.5, 0.5, "Please run Global Inversion & Peak Deconvolution first\nto estimate Equivalent Circuit Model (ECM).", 
                    ha='center', va='center', transform=ax.transAxes, color='gray', fontsize=13)
            self.plot_panel.canvas.draw()
            return

        r_inf = getattr(self.data_state, 'R_inf', 0.0)
        l_0 = getattr(self.data_state, 'L_0', 0.0)
        c_0 = getattr(self.data_state, 'C_0', None)
        
        d_ln_tau = np.log(self.data_state.tau_vec[1]) - np.log(self.data_state.tau_vec[0])
        peaks = self.data_state.peak_params
        num_peaks = len(peaks) if peaks is not None else 0

        series_elements = []
        if l_0 > 1e-12:
            series_elements.append("L0")
        series_elements.append("Rs")
        
        branch_strs = [f"(R{i+1} // C{i+1})" for i in range(num_peaks)]
        full_circuit_elements = series_elements + branch_strs
        if c_0 is not None:
            full_circuit_elements.append("C0")

        lines = []
        lines.append("Equivalent Circuit Model (ECM) Topology & Parameters (Single EIS)")
        lines.append("-" * 72)
        
        lines.append("Model Topology:")
        chunk_size = 3
        for idx in range(0, len(full_circuit_elements), chunk_size):
            chunk = full_circuit_elements[idx:idx+chunk_size]
            prefix = "  " if idx == 0 else "     + "
            lines.append(prefix + " + ".join(chunk))

        lines.append("")
        lines.append("• Discrete & Series Elements:")
        lines.append(f"   Series Resistor   (Rs / R_ohm) :  {r_inf:.4f} Ω")
        if l_0 > 1e-12:
            lines.append(f"   Parasitic Inductor (L0)         :  {l_0 * 1e6:.4f} μH ({l_0:.3e} H)")
        if c_0 is not None:
            lines.append(f"   Serial Capacitor   (C0)         :  {c_0:.4e} F")

        if num_peaks > 0 and self.data_state.gamma_peaks is not None:
            lines.append("\n• Parallel Branches (from Deconvoluted Peaks):")
            for i, p in enumerate(peaks):
                tau_c = np.exp(p[1])
                freq_c = 1.0 / (2.0 * np.pi * tau_c)
                r_k = float(np.sum(self.data_state.gamma_peaks[:, i]) * d_ln_tau)
                c_k = float(tau_c / r_k) if r_k > 1e-6 else 0.0
                lines.append(f"   Branch #{i+1:<2}: R{i+1:<2} = {r_k:<9.4f} Ω | C{i+1:<2} = {c_k:<10.3e} F | f0 = {freq_c:<9.2e} Hz")
        else:
            lines.append("\n  (Note: Run Peak Deconvolution to extract R_ct, R_sei and C_dl branches)")

        text_content = "\n".join(lines)
        total_rows = len(lines)
        font_size = 10 if total_rows <= 12 else (9 if total_rows <= 17 else 8)

        ax.text(0.04, 0.94, text_content, transform=ax.transAxes, fontsize=font_size, 
                family='monospace', verticalalignment='top',
                bbox=dict(boxstyle='round,pad=1.0', facecolor='#F8FAFC', edgecolor='#CBD5E1', linewidth=1.5))
        ax.axis('off')
        self.plot_panel.canvas.draw()
