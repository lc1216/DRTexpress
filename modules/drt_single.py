# modules/drt_single.py
import os
import numpy as np
import pandas as pd
from PyQt6.QtWidgets import QWidget, QFileDialog, QHBoxLayout
from PyQt6.QtCore import pyqtSignal
from core.models import DRTDataState
from core.workers import GlobalInversionWorker, PeakDeconvWorker, KKWorker
from modules.components import ControlPanel, PlotPanel

class ModDrtSingle(QWidget):
    """集成单次高级图形阻抗解卷积系统的业务控制中枢模块"""
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.data_state = DRTDataState()
        self.worker = None
        self.peak_worker = None
        self.kk_worker = None
        self.plot_panel = PlotPanel()
        self._init_ui()

    def _init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        self.ctrl_panel = ControlPanel()
        main_layout.addWidget(self.ctrl_panel)
        
        self.ctrl_panel.load_requested.connect(self._handle_data_load)
        self.ctrl_panel.run_inversion_requested.connect(self._start_inversion)
        self.ctrl_panel.export_config_requested.connect(self._export_config)
        self.ctrl_panel.export_report_requested.connect(self._export_report)
        self.ctrl_panel.axis_update_requested.connect(self._refresh_plot)
        self.plot_panel.dd_view.currentTextChanged.connect(self._refresh_plot)
        
        self.ctrl_panel.run_peak_requested.connect(self._start_peak_deconv)
        self.ctrl_panel.run_kk_requested.connect(self._start_kk_check)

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
                
            self.data_state.clear_results()
            self.data_state.freq = f_vec
            self.data_state.Z_exp = Z
            
            self.log_ready.emit(f"✅ 成功加载单组阻抗谱: {os.path.basename(file_path)} ({len(f_vec)} 个数据点)")
            self.ctrl_panel.enable_processing(True)
            self.ctrl_panel.enable_post_processing(False)
            self.plot_panel.dd_view.setCurrentText('Nyquist Plot (EIS Data)')
            self._refresh_plot()
            
        except Exception as e:
            self.log_ready.emit(f"❌ 文件读取崩溃: {str(e)}")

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
        
        self.ctrl_panel.enable_post_processing(False)
        self.peak_worker = PeakDeconvWorker(self.data_state, num_peaks, mode)
        self.peak_worker.log_msg.connect(self.log_ready.emit)
        self.peak_worker.error.connect(self.log_ready.emit)
        self.peak_worker.result_ready.connect(self._handle_peak_result)
        self.peak_worker.finished.connect(lambda: self.ctrl_panel.enable_post_processing(True))
        self.peak_worker.start()

    def _handle_peak_result(self, res):
        self.data_state.gamma_peaks = res['gamma_peaks']
        self.data_state.gamma_peak_sum = res['gamma_peak_sum']
        self.data_state.peak_params = res['peak_params']
        
        self.plot_panel.dd_view.setCurrentText('Peak Deconvolution')
        self._refresh_plot()

    def _start_kk_check(self):
        if self.data_state.Z_exp is None:
            self.log_ready.emit("❌ 无法校验：请先加载 EIS 基础实验阻抗谱。")
            return
            
        self.ctrl_panel.enable_post_processing(False)
        self.kk_worker = KKWorker(self.data_state)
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

    def _export_config(self):
        """仅提取并导出当前模式下真实生效的拟合算法与物理参数"""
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
                f.write(f"# DRT Active Inversion Configuration\n")
                f.write(f"# Mode: {mode} | Framework: {fw}\n")
                f.write("# ========================================================\n\n")
                
                # 1. 通用基础物理项
                f.write("# --- Basic Physical Models ---\n")
                f.write(f"Global_Mode = {mode}\n")
                f.write(f"Data_Used = {ui.dd_data.currentText()}\n")
                f.write(f"Use_L0 = {ui.cb_L0.isChecked()}\n")
                f.write(f"Use_C0 = {ui.cb_C0.isChecked()}\n\n")

                # 2. 算法分支条件导出
                if mode == 'Standard DRT':
                    f.write("# --- Algorithm & Kernel Settings ---\n")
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
                    f.write("# --- Bayesian Inference Settings ---\n")
                    bayes_method = ui.dd_bayes_method.currentText()
                    f.write(f"Bayes_Method = {bayes_method}\n")
                    if bayes_method == 'ARD Regression (Sklearn)':
                        f.write(f"ARD_Max_Iter = {ui.spin_ard_iter.value()}\n")
                        f.write(f"ARD_Tol = {ui.spin_ard_tol.value()}\n")
                    f.write(f"Use_Edge = {ui.cb_edge.isChecked()}\n\n")

                # 3. 超参数与网格求解项
                f.write("# --- Hyperparameters & Discretization ---\n")
                use_gcv = ui.cb_gcv.isChecked()
                f.write(f"Use_GCV = {use_gcv}\n")
                if not use_gcv:
                    f.write(f"Manual_Lambda = {ui.spin_lam.value()}\n")
                f.write(f"Grid_Density = {ui.spin_density.value()}\n")
                f.write(f"Tau_Ext = {ui.spin_tau_ext.value()}\n")

            self.log_ready.emit(f"✅ 纯净版配置参数导出完毕: {os.path.basename(file_path)}")
        except Exception as e:
            self.log_ready.emit(f"❌ 导出配置文件失败: {str(e)}")

    def _export_report(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Report", "DRT_Output.xlsx", "Excel Files (*.xlsx)"
        )
        if not file_path: 
            return
            
        try:
            df_eis = pd.DataFrame({
                'Freq_Hz': self.data_state.freq, 
                'Z_Re': np.real(self.data_state.Z_exp), 
                'Z_Im': np.imag(self.data_state.Z_exp)
            })
            with pd.ExcelWriter(file_path) as writer:
                df_eis.to_excel(writer, sheet_name='EIS_Fit', index=False)
                if self.data_state.gamma is not None:
                    df_drt = pd.DataFrame({
                        'Tau_s': self.data_state.tau_vec,
                        'Gamma_Ohm': self.data_state.gamma
                    })
                    df_drt.to_excel(writer, sheet_name='DRT_Distribution', index=False)
                    
            self.log_ready.emit(f"✅ 完整分析报告生成成功: {os.path.basename(file_path)}")
        except Exception as e:
            self.log_ready.emit(f"❌ 报告导出失败: {e}")

    def _refresh_plot(self):
        self.plot_panel.update_plot(
            self.data_state, 
            self.plot_panel.dd_view.currentText(), 
            self.ctrl_panel.get_axis_config()
        )