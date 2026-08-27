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
        """触发分峰解卷积多线程"""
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
        """刷新显示分峰解卷积谱图"""
        self.data_state.gamma_peaks = res['gamma_peaks']
        self.data_state.gamma_peak_sum = res['gamma_peak_sum']
        self.data_state.peak_params = res['peak_params']
        
        self.plot_panel.dd_view.setCurrentText('Peak Deconvolution')
        self._refresh_plot()

    def _start_kk_check(self):
        """触发 Kramers-Kronig 依从性判定多线程流水线"""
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
        """刷新并渲染 K-K 校验相对误差残差谱图"""
        self.data_state.KK_res_re = res['KK_res_re']
        self.data_state.KK_res_im = res['KK_res_im']
        
        self.plot_panel.dd_view.setCurrentText('K-K Validation Residuals')
        self._refresh_plot()

    def _export_config(self):
        """导出当前界面参数至配置文件以供批处理使用"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Config", "DRT_Parameters.txt", "Text Files (*.txt)"
        )
        if not file_path: 
            return

        try:
            if hasattr(self.ctrl_panel, 'get_params') and callable(self.ctrl_panel.get_params):
                params = self.ctrl_panel.get_params()
            else:
                ui = self.ctrl_panel
                params = {
                    'Use_GCV': ui.cb_gcv.isChecked() if hasattr(ui, 'cb_gcv') else True,
                    'Manual_Lambda': ui.spin_lam.value() if hasattr(ui, 'spin_lam') else 0.001,
                    'Grid_Density': ui.spin_density.value() if hasattr(ui, 'spin_density') else 20,
                    'Tau_Ext': ui.spin_tau_ext.value() if hasattr(ui, 'spin_tau_ext') else 1000.0,
                    'Use_Edge': ui.cb_edge.isChecked() if hasattr(ui, 'cb_edge') else True,
                    'L1_Ratio': ui.spin_l1.value() if hasattr(ui, 'spin_l1') else 0.0,
                    'Use_RBF': ui.cb_rbf.isChecked() if hasattr(ui, 'cb_rbf') else True,
                    'Use_L0': ui.cb_l0.isChecked() if hasattr(ui, 'cb_l0') else True,
                    'Use_C0': ui.cb_c0.isChecked() if hasattr(ui, 'cb_c0') else False,
                }

            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("# DRTexpress Parameter Config\n")
                for k, v in params.items():
                    f.write(f"{k} = {v}\n")

            self.log_ready.emit(f"✅ 当前配置参数已导出到: {os.path.basename(file_path)}")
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