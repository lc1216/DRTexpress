# modules/drt_single.py
import os
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import QWidget, QFileDialog, QHBoxLayout, QMessageBox
from PyQt6.QtCore import pyqtSignal
from core.models import DRTDataState, DRTParameters
from core.workers import GlobalInversionWorker, PeakDeconvWorker, KKWorker
from modules.components import ControlPanel, PlotPanel

class ModDrtSingle(QWidget):
    """集成单次高级图形阻抗解卷积系统的业务控制中枢模块"""
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.data_state = DRTDataState()
        self.raw_freq = None  # 备份未裁剪的完整频率
        self.raw_Z = None     # 备份未裁剪的完整阻抗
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
        
        # 信号槽全功能绑定
        self.ctrl_panel.load_requested.connect(self._handle_data_load)
        self.ctrl_panel.trim_requested.connect(self._handle_freq_trim)
        self.ctrl_panel.run_inversion_requested.connect(self._start_inversion)
        self.ctrl_panel.export_config_requested.connect(self._export_config)
        self.ctrl_panel.export_report_requested.connect(self._export_report)
        self.ctrl_panel.export_drt_requested.connect(self._export_drt_data)
        self.ctrl_panel.axis_update_requested.connect(self._refresh_plot)
        self.plot_panel.dd_view.currentTextChanged.connect(self._refresh_plot)
        
        self.ctrl_panel.run_peak_requested.connect(self._start_peak_deconv)
        self.ctrl_panel.run_kk_requested.connect(self._start_kk_check)

        # 画布交互编辑联动信号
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
            
            # 自动同步更新频段裁剪控件
            self.ctrl_panel.update_freq_range(float(np.min(f_vec)), float(np.max(f_vec)))

            self.log_ready.emit(f"✅ 成功加载阻抗谱: {os.path.basename(file_path)} ({len(f_vec)} 个点, {np.min(f_vec):.2e}Hz ~ {np.max(f_vec):.2e}Hz)")
            self.ctrl_panel.enable_processing(True)
            self.ctrl_panel.enable_post_processing(False)
            self.plot_panel.dd_view.setCurrentText('Nyquist Plot (EIS Data)')
            self._refresh_plot()
            
        except Exception as e:
            self.log_ready.emit(f"❌ 文件读取崩溃: {str(e)}")

    def _handle_freq_trim(self, f_min: float, f_max: float):
        """执行自适应频段截断，剥离超高频感抗伪影与极低频漂移"""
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
        
        # 将 Pseudo-Voigt 四参数矩阵同步至交互面板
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

    def _export_drt_data(self):
        """专门导出用于 Origin 作图的 DRT 分布与各分峰解卷积多列数据"""
        if self.data_state.gamma is None or self.data_state.tau_vec is None:
            QMessageBox.warning(self, "Warning", "请先执行 2. Run Global Inversion 获取 DRT 结果！")
            return

        default_name = f"{self.current_filename}_DRT_Peaks.txt"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export DRT & Peaks Data", default_name, "Text Files (*.txt);;CSV Files (*.csv)"
        )
        if not file_path:
            return

        try:
            sep = ',' if file_path.endswith('.csv') else '\t'
            tau = self.data_state.tau_vec
            
            drt_export_dict = {
                'Tau_s': tau,
                'Log_Tau': np.log10(tau),
                'Freq_Hz': 1.0 / (2.0 * np.pi * tau),
                'Gamma_DRT_Exp': self.data_state.gamma
            }

            if self.data_state.gamma_lower is not None and not np.array_equal(self.data_state.gamma_lower, self.data_state.gamma):
                drt_export_dict['Gamma_Lower'] = self.data_state.gamma_lower
                drt_export_dict['Gamma_Upper'] = self.data_state.gamma_upper

            if self.data_state.gamma_peaks is not None and len(self.data_state.gamma_peaks) > 0:
                drt_export_dict['Gamma_Peak_Sum'] = self.data_state.gamma_peak_sum
                num_peaks = self.data_state.gamma_peaks.shape[1]
                for i in range(num_peaks):
                    drt_export_dict[f'Peak_{i+1}'] = self.data_state.gamma_peaks[:, i]

            df_export = pd.DataFrame(drt_export_dict)
            df_export.to_csv(file_path, sep=sep, index=False, float_format='%.8e')

            self.log_ready.emit(f"✅ DRT 及分峰数据已导出至: {os.path.basename(file_path)}")
            QMessageBox.information(self, "Success", f"多列数据导出成功，可直接导入 Origin 作图:\n{file_path}")
        except Exception as e:
            self.log_ready.emit(f"❌ 导出 DRT 数据失败: {str(e)}")
            QMessageBox.critical(self, "Export Error", f"导出失败: {str(e)}")

    def _export_config(self):
        """导出当前生效的完整算法与超参数规格配置文件"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Config", "DRT_Parameters.txt", "Text Files (*.txt)"
        )
        if not file_path: 
            return

        try:
            ui = self.ctrl_panel
            mode = ui.dd_mode.currentText()
            fw = ui.dd_fw.currentText()

            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("# ========================================================\n")
                f.write(f"# DRT Active Inversion Configuration Specification\n")
                f.write(f"# Global Mode: {mode} | Framework: {fw}\n")
                f.write("# ========================================================\n\n")
                
                f.write("# --- 1. Basic Physical Models ---\n")
                f.write(f"Global_Mode = {mode}\n")
                f.write(f"Data_Used = {ui.dd_data.currentText()}\n")
                f.write(f"Use_L0 = {ui.cb_L0.isChecked()}\n")
                f.write(f"Use_C0 = {ui.cb_C0.isChecked()}\n\n")

                f.write("# --- 2. Regularization & Numerical Settings ---\n")
                if mode == 'Standard DRT':
                    f.write(f"Framework = {fw}\n")
                    if fw == 'Discrete Regularization':
                        kernel = ui.dd_kernel.currentText()
                        f.write(f"Reg_Kernel = {kernel}\n")
                        f.write(f"Deriv_Order = {ui.dd_deriv.currentText()}\n")
                        if kernel in ['Elastic Net', 'TV Regularization']:
                            f.write(f"Sparsity_Alpha = {ui.spin_alpha.value()}\n")
                    elif fw == 'Basis Functions':
                        f.write(f"Basis_Auto = {ui.cb_basis_auto.isChecked()}\n")
                        f.write(f"Basis_Type = {ui.dd_basis.currentText()}\n")
                        f.write(f"RBF_Shape = {ui.dd_rbf_shape.currentText()}\n")
                        f.write(f"RBF_Val = {ui.spin_rbf_val.value()}\n")
                    f.write(f"Use_Edge = {ui.cb_edge.isChecked()}\n\n")

                elif mode == 'Bayesian DRT':
                    bayes_method = ui.dd_bayes_method.currentText()
                    f.write(f"Bayes_Method = {bayes_method}\n")
                    if bayes_method == 'ARD Regression (Sklearn)':
                        f.write(f"ARD_Max_Iter = {ui.spin_ard_iter.value()}\n")
                        f.write(f"ARD_Tol = {ui.spin_ard_tol.value()}\n")
                    f.write(f"Use_Edge = {ui.cb_edge.isChecked()}\n\n")

                f.write("# --- 3. Hyperparameters & Grid Resolution ---\n")
                use_gcv = ui.cb_gcv.isChecked()
                f.write(f"Use_GCV = {use_gcv}\n")
                if not use_gcv:
                    f.write(f"Manual_Lambda = {ui.spin_lam.value()}\n")
                f.write(f"Grid_Density = {ui.spin_density.value()}\n")
                f.write(f"Tau_Ext = {ui.spin_tau_ext.value()}\n")
                f.write(f"CI_Method = {ui.dd_ci.currentText()}\n\n")

                f.write("# --- 4. Peak Deconvolution Settings ---\n")
                f.write(f"Peak_Fit_Mode = {ui.dd_peak_mode.currentText()}\n")
                f.write(f"Num_Peaks = {ui.spin_peaks.value()}\n")

            self.log_ready.emit(f"✅ 纯净配置参数导出完毕: {os.path.basename(file_path)}")
        except Exception as e:
            self.log_ready.emit(f"❌ 导出配置文件失败: {str(e)}")

    def _export_report(self):
        """导出包含 EIS_Fit、DRT_Distribution、分峰图曲线及分峰参数汇总的 Excel 分析报告"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Report", f"{self.current_filename}_Analysis_Report.xlsx", "Excel Files (*.xlsx)"
        )
        if not file_path: 
            return
            
        try:
            with pd.ExcelWriter(file_path) as writer:
                # 1. 基础阻抗拟合表
                df_eis = pd.DataFrame({
                    'Freq_Hz': self.data_state.freq, 
                    'Z_Re_Exp': np.real(self.data_state.Z_exp), 
                    'Z_Im_Exp': np.imag(self.data_state.Z_exp),
                    'Neg_Z_Im_Exp': -np.imag(self.data_state.Z_exp),
                    'Z_Re_Fit': np.real(self.data_state.Z_fit) if self.data_state.Z_fit is not None else np.nan,
                    'Z_Im_Fit': np.imag(self.data_state.Z_fit) if self.data_state.Z_fit is not None else np.nan,
                    'Neg_Z_Im_Fit': -np.imag(self.data_state.Z_fit) if self.data_state.Z_fit is not None else np.nan
                })
                df_eis.to_excel(writer, sheet_name='EIS_Fit', index=False)

                # 2. DRT 弛豫时间分布表
                if self.data_state.gamma is not None:
                    drt_dict = {
                        'Tau_s': self.data_state.tau_vec,
                        'Freq_Hz': 1.0 / (2 * np.pi * self.data_state.tau_vec),
                        'Gamma_Ohm': self.data_state.gamma
                    }
                    if self.data_state.gamma_lower is not None and not np.array_equal(self.data_state.gamma_lower, self.data_state.gamma):
                        drt_dict['Gamma_Lower_Ohm'] = self.data_state.gamma_lower
                        drt_dict['Gamma_Upper_Ohm'] = self.data_state.gamma_upper
                    df_drt = pd.DataFrame(drt_dict)
                    df_drt.to_excel(writer, sheet_name='DRT_Distribution', index=False)

                # 3. 分峰解卷积曲线表
                if self.data_state.gamma_peaks is not None and len(self.data_state.gamma_peaks) > 0:
                    peak_dict = {
                        'Tau_s': self.data_state.tau_vec,
                        'Gamma_DRT_Exp': self.data_state.gamma,
                        'Gamma_Peak_Sum': self.data_state.gamma_peak_sum
                    }
                    num_peaks = self.data_state.gamma_peaks.shape[1]
                    for i in range(num_peaks):
                        peak_dict[f'Peak_{i+1}_Ohm'] = self.data_state.gamma_peaks[:, i]
                    pd.DataFrame(peak_dict).to_excel(writer, sheet_name='Peak_Deconvolution', index=False)

                    # 4. 分峰物理参数统计表 (支持 Pseudo-Voigt 的 FWHM 与混合比 Eta)
                    if self.data_state.peak_params is not None:
                        params_records = []
                        for i, p in enumerate(self.data_state.peak_params):
                            amp, mu, sigma = p[0], p[1], p[2]
                            eta = p[3] if len(p) > 3 else 0.25
                            tau_center = np.exp(mu)
                            freq_center = 1.0 / (2.0 * np.pi * tau_center)
                            # 积分估算单个峰对应的极化内阻贡献 (Ohm)
                            d_ln_tau = np.log(self.data_state.tau_vec[1]) - np.log(self.data_state.tau_vec[0])
                            r_polarization = np.sum(self.data_state.gamma_peaks[:, i]) * d_ln_tau
                            
                            params_records.append({
                                'Peak_Index': f'Peak {i+1}',
                                'Amplitude_Ohm': amp,
                                'Tau_Center_s': tau_center,
                                'Freq_Center_Hz': freq_center,
                                'Width_Sigma': sigma,
                                'Lorentz_Fraction_Eta': eta,
                                'Polarization_Resistance_Ohm': r_polarization
                            })
                        pd.DataFrame(params_records).to_excel(writer, sheet_name='Peak_Parameters', index=False)

            self.log_ready.emit(f"✅ 完整分析报告生成成功: {os.path.basename(file_path)}")
            QMessageBox.information(self, "Success", f"包含全部曲线与物理参数的分析报告已导出至:\n{file_path}")
        except Exception as e:
            self.log_ready.emit(f"❌ 报告导出失败: {e}")
            QMessageBox.critical(self, "Export Error", f"导出报告失败: {e}")

    def _refresh_plot(self):
        self.plot_panel.update_plot(
            self.data_state, 
            self.plot_panel.dd_view.currentText(), 
            self.ctrl_panel.get_axis_config()
        )