# modules/drt_single.py
import os
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import (QWidget, QFileDialog, QHBoxLayout, QVBoxLayout, 
                             QMessageBox, QDialog, QCheckBox, QPushButton, 
                             QLabel, QGroupBox, QRadioButton)
from PyQt6.QtCore import pyqtSignal
from core.models import DRTDataState, DRTParameters
from core.workers import GlobalInversionWorker, PeakDeconvWorker, KKWorker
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
        self.ctrl_panel.axis_update_requested.connect(self._refresh_plot)
        self.plot_panel.dd_view.currentTextChanged.connect(self._refresh_plot)
        self.plot_panel.peaks_interacted.connect(self._handle_peaks_interacted)

    def _handle_peaks_interacted(self, taus: list):
        self.ctrl_panel.sync_peak_params_from_ui(taus)
        self.log_ready.emit(f"🖐️ 峰位更新: 共 {len(taus)} 个峰，中心时间常数: " + 
                            ", ".join([f"{t:.2e}s" for t in taus]))

    def _handle_data_load(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load EIS Data", "", "Text/CSV Files (*.txt *.csv);;All Files (*)"
        )
        if not file_path: 
            return
            
        try:
            data_list = []
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith(('%', '#')): 
                        continue
                    parts = line.replace(',', ' ').split()
                    try:
                        nums = [float(p) for p in parts]
                        if len(nums) >= 3: 
                            data_list.append(nums[:3])
                    except ValueError: 
                        continue
                        
            data_matrix = np.array(data_list)
            if data_matrix.shape[0] == 0 or data_matrix.shape[1] < 3:
                raise ValueError("无效的数据格式。至少需要3列 (Freq, Z', Z'').")
            
            f_vec = data_matrix[:, 0]
            Z = data_matrix[:, 1] + 1j * data_matrix[:, 2]
            
            valid = f_vec > 0
            f_vec = f_vec[valid]
            Z = Z[valid]
            
            if f_vec[0] < f_vec[-1]: 
                f_vec = f_vec[::-1]
                Z = Z[::-1]
                
            self.raw_freq = f_vec.copy()
            self.raw_Z = Z.copy()

            self.data_state.clear_results()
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
        if self.raw_freq is None or self.raw_Z is None:
            QMessageBox.warning(self, "Warning", "请先加载原始 EIS 数据！")
            return

        mask = (self.raw_freq >= f_min) & (self.raw_freq <= f_max)
        if np.sum(mask) < 10:
            QMessageBox.critical(self, "Trim Error", "裁剪后有效点数少于 10 个，截断范围过于严苛！")
            return

        self.data_state.clear_results()
        self.data_state.freq = self.raw_freq[mask]
        self.data_state.Z_exp = self.raw_Z[mask]

        self.log_ready.emit(f"✂️ 频段裁剪完成: 保留 {len(self.data_state.freq)}/{len(self.raw_freq)} 个频点 ({f_min:.2e}Hz ~ {f_max:.2e}Hz)")
        self.ctrl_panel.enable_processing(True)
        self.ctrl_panel.enable_post_processing(False)
        self._refresh_plot()

    def _start_inversion(self, params):
        self.ctrl_panel.enable_processing(False)
        self.worker = GlobalInversionWorker(self.data_state, params)
        self.worker.log_msg.connect(self.log_ready.emit)
        self.worker.error.connect(self.log_ready.emit)
        self.worker.result_ready.connect(self._handle_inversion_result)
        self.worker.finished.connect(lambda: self.ctrl_panel.enable_processing(True))
        self.worker.start()

    def _handle_inversion_result(self, res):
        self.data_state.tau_vec = res['tau_vec']
        self.data_state.gamma = res['gamma']
        self.data_state.gamma_lower = res.get('gamma_lower')
        self.data_state.gamma_upper = res.get('gamma_upper')
        self.data_state.Z_fit = res['Z_fit']
        self.data_state.R_inf = res['R_inf']
        
        self.data_state.L_0 = res.get('L_0', 0.0)
        c_inv = res.get('C_inv', 0.0)
        self.data_state.C_0 = (1.0 / c_inv) if c_inv > 1e-12 else None

        self.ctrl_panel.enable_post_processing(True)
        self.plot_panel.dd_view.setCurrentText('Relaxation Time (DRT)')
        self._refresh_plot()

    def _start_peak_deconv(self):
        if self.data_state.gamma is None:
            self.log_ready.emit("❌ 无法分峰：请先执行 2. Run Global Inversion 获取 DRT 曲线。")
            return
            
        num_peaks = self.ctrl_panel.spin_peaks.value()
        mode = self.ctrl_panel.dd_peak_mode.currentText()
        manual_str = self.ctrl_panel.edit_manual_tau.text().strip() if hasattr(self.ctrl_panel, 'edit_manual_tau') else ""
        
        self.ctrl_panel.enable_post_processing(False)
        self.peak_worker = PeakDeconvWorker(self.data_state, num_peaks, mode, manual_str)
        self.peak_worker.log_msg.connect(self.log_ready.emit)
        self.peak_worker.error.connect(self.log_ready.emit)
        self.peak_worker.result_ready.connect(self._handle_peak_result)
        self.peak_worker.finished.connect(lambda: self.ctrl_panel.enable_post_processing(True))
        self.peak_worker.start()

    def _handle_peak_result(self, res):
        self.data_state.gamma_peaks = res['gamma_peaks']
        self.data_state.gamma_peak_sum = res['gamma_peak_sum']
        self.data_state.peak_params = res['peak_params']
        
        self.plot_panel.interactive_peaks = [list(p) for p in res['peak_params']]
        self.plot_panel.dd_view.setCurrentText('Peak Deconvolution')
        self._refresh_plot()

    def _start_kk_check(self):
        if self.data_state.Z_exp is None or self.data_state.gamma is None:
            self.log_ready.emit("❌ 无法校验：请先加载数据并执行全局反演。")
            return
            
        self.ctrl_panel.enable_post_processing(False)
        ui = self.ctrl_panel
        current_params = DRTParameters(
            use_L0=ui.cb_L0.isChecked(), use_C0=ui.cb_C0.isChecked(),
            mode=ui.dd_mode.currentText(), framework=ui.dd_fw.currentText(),
            data_used=ui.dd_data.currentText(), bayes_method=ui.dd_bayes_method.currentText(),
            ard_max_iter=ui.spin_ard_iter.value(), ard_tol=ui.spin_ard_tol.value(),
            reg_kernel=ui.dd_kernel.currentText(),
            sparsity_alpha=ui.spin_alpha.value(), deriv_order=ui.dd_deriv.currentText(),
            use_edge=ui.cb_edge.isChecked(),
            basis_auto=ui.cb_basis_auto.isChecked(), basis_type=ui.dd_basis.currentText(),
            rbf_shape=ui.dd_rbf_shape.currentText(), rbf_val=ui.spin_rbf_val.value(),
            use_gcv=ui.cb_gcv.isChecked(), lam_manual=ui.spin_lam.value(),
            density=ui.spin_density.value(), tau_ext=ui.spin_tau_ext.value(),
            ci_method=ui.dd_ci.currentText(), peak_mode=ui.dd_peak_mode.currentText(),
            num_peaks=ui.spin_peaks.value()
        )
        
        self.kk_worker = KKWorker(self.data_state, params=current_params)
        self.kk_worker.log_msg.connect(self.log_ready.emit)
        self.kk_worker.error.connect(self.log_ready.emit)
        self.kk_worker.result_ready.connect(self._handle_kk_result)
        self.kk_worker.finished.connect(lambda: self.ctrl_panel.enable_post_processing(True))
        self.kk_worker.start()

    def _handle_kk_result(self, res):
        self.data_state.KK_res_re = res['KK_res_re']
        self.data_state.KK_res_im = res['KK_res_im']
        self.plot_panel.dd_view.setCurrentText('K-K Validation Residuals')
        self._refresh_plot()

    def _open_export_dialog(self):
        """打开多文件选择导出对话框，独立输出各模块数据并保存分峰配置"""
        if self.data_state.gamma is None or self.data_state.tau_vec is None:
            QMessageBox.warning(self, "Warning", "请先执行 2. Run Global Inversion 获取反演数据！")
            return

        has_peaks = self.data_state.gamma_peaks is not None and len(self.data_state.gamma_peaks) > 0
        has_kk = self.data_state.KK_res_re is not None and self.data_state.KK_res_im is not None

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

            # 3. 导出 K-K 验证残差独立文件
            if opts['kk'] and has_kk:
                f = self.data_state.freq
                z_mag = np.abs(self.data_state.Z_exp)
                denom = np.maximum(z_mag, np.mean(z_mag) * 0.05)
                rel_re = (self.data_state.KK_res_re / denom) * 100.0
                rel_im = (self.data_state.KK_res_im / denom) * 100.0

                kk_df = pd.DataFrame({
                    'Frequency_Hz': f,
                    'Re_Error_Percent': rel_re,
                    'Im_Error_Percent': rel_im,
                    'Delta_Re_Ohm': self.data_state.KK_res_re,
                    'Delta_Im_Ohm': self.data_state.KK_res_im
                })
                fp_kk = os.path.join(target_dir, f"{base_name}_KK_Residuals{ext}")
                kk_df.to_csv(fp_kk, sep=sep, index=False, float_format='%.8e')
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
            if opts['cfg']:
                ui = self.ctrl_panel
                mode = ui.dd_mode.currentText()
                fw = ui.dd_fw.currentText()
                fp_cfg = os.path.join(target_dir, f"{base_name}_Parameters.txt")
                with open(fp_cfg, 'w', encoding='utf-8') as f:
                    f.write("# ========================================================\n")
                    f.write("# DRT Inversion and Peak Deconvolution Configuration\n")
                    f.write("# ========================================================\n\n")
                    f.write("[Core_Parameters]\n")
                    f.write(f"Global_Mode = {mode}\n")
                    f.write(f"Framework = {fw}\n")
                    f.write(f"Data_Used = {ui.dd_data.currentText()}\n")
                    f.write(f"Use_L0 = {ui.cb_L0.isChecked()}\n")
                    f.write(f"Use_C0 = {ui.cb_C0.isChecked()}\n")
                    if mode == 'Standard DRT':
                        if fw == 'Discrete Regularization':
                            f.write(f"Reg_Kernel = {ui.dd_kernel.currentText()}\n")
                            f.write(f"Deriv_Order = {ui.dd_deriv.currentText()}\n")
                            f.write(f"Sparsity_Alpha = {ui.spin_alpha.value()}\n")
                        elif fw == 'Basis Functions':
                            f.write(f"Basis_Auto = {ui.cb_basis_auto.isChecked()}\n")
                            f.write(f"Basis_Type = {ui.dd_basis.currentText()}\n")
                            f.write(f"RBF_Shape = {ui.dd_rbf_shape.currentText()}\n")
                            f.write(f"RBF_Val = {ui.spin_rbf_val.value()}\n")
                    f.write(f"Use_Edge = {ui.cb_edge.isChecked()}\n")
                    f.write(f"Use_GCV = {ui.cb_gcv.isChecked()}\n")
                    if not ui.cb_gcv.isChecked():
                        f.write(f"Manual_Lambda = {ui.spin_lam.value()}\n")
                    f.write(f"Grid_Density = {ui.spin_density.value()}\n")
                    f.write(f"Tau_Ext = {ui.spin_tau_ext.value()}\n")
                    f.write(f"f_min = {ui.spin_f_min.value()}\n")
                    f.write(f"f_max = {ui.spin_f_max.value()}\n\n")

                    f.write("[Peak_Deconvolution]\n")
                    if has_peaks and self.data_state.peak_params is not None:
                        peaks = self.data_state.peak_params
                        num_p = len(peaks)
                        tau_list = [float(np.exp(p[1])) for p in peaks]
                        freq_list = [float(1.0 / (2.0 * np.pi * t)) for t in tau_list]
                        sigma_list = [float(p[2]) for p in peaks]
                        
                        f.write("Peak_Deconv_Enabled = True\n")
                        f.write(f"Num_Peaks = {num_p}\n")
                        f.write(f"Peak_Tau_Positions = {', '.join([f'{t:.6e}' for t in tau_list])}\n")
                        f.write(f"Peak_Freq_Positions = {', '.join([f'{fq:.2f}' for fq in freq_list])}\n")
                        f.write(f"Peak_Sigmas = {', '.join([f'{s:.4f}' for s in sigma_list])}\n")
                    else:
                        f.write("Peak_Deconv_Enabled = False\n")
                        f.write(f"Num_Peaks = {ui.spin_peaks.value()}\n")
                        f.write("Peak_Tau_Positions = \n")
                        f.write("Peak_Freq_Positions = \n")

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