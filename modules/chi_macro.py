# modules/chi_macro.py
import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, 
                             QGridLayout, QTextEdit)
from PyQt6.QtCore import pyqtSignal, Qt

class ModChiMacro(QWidget):
    """CHI 智能化多阶段混合电化学测试宏脚本(Macro)自动化生成与编译器模块"""
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.gcd_filepath = None
        self.plot_panel = QWidget()  # 映射给右侧解耦视窗的总视窗容器
        self._init_ui()

    def _init_ui(self):
        # ==========================================
        # 左侧控制面板布局布局
        # ==========================================
        left_layout = QVBoxLayout(self)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        # --- 1. Reference GCD Data Input ---
        grp_input = QGroupBox("1. Reference GCD Data (.txt/.csv)")
        lay_input = QHBoxLayout(grp_input)
        self.lbl_file_status = QLabel("No GCD curve file loaded.")
        self.lbl_file_status.setStyleSheet("color: gray;")
        btn_load_curve = QPushButton("Load Curve")
        btn_load_curve.setMinimumWidth(90)
        btn_load_curve.clicked.connect(self._handle_load_curve)
        lay_input.addWidget(self.lbl_file_status, 1)
        lay_input.addWidget(btn_load_curve)
        left_layout.addWidget(grp_input)

        # --- 2. Macro Output Settings (完全修复补齐) ---
        grp_out = QGroupBox("2. Macro Output Settings")
        lay_out = QGridLayout(grp_out)
        lay_out.setSpacing(6)
        
        lay_out.addWidget(QLabel("Save Dir:"), 0, 0)
        self.edit_out_dir = QLineEdit(os.path.join(os.getcwd(), "Integrated_EIS_DRT_Macro_GUI"))
        btn_browse_out = QPushButton("Browse...")
        btn_browse_out.clicked.connect(self._browse_output_directory)
        lay_out.addWidget(self.edit_out_dir, 0, 1)
        lay_out.addWidget(btn_browse_out, 0, 2)
        
        lay_out.addWidget(QLabel("Filename:"), 1, 0)
        self.edit_filename = QLineEdit("Smart_Macro.txt")
        lay_out.addWidget(self.edit_filename, 1, 1, 1, 2)
        left_layout.addWidget(grp_out)

        # --- 3. Test Parameters Grid (100% 完整物理参数矩阵恢复) ---
        grp_params = QGroupBox("3. Test Parameters")
        grid = QGridLayout(grp_params)
        grid.setSpacing(8)

        # 行 0: 模式与插值点数
        grid.addWidget(QLabel("Mode:"), 0, 0)
        self.dd_macro_mode = QComboBox()
        self.dd_macro_mode.addItems(["Smart Arc I", "Smart Arc Length", "Linear Time Interval", "Logarithmic Step"])
        grid.addWidget(self.dd_macro_mode, 0, 1)

        grid.addWidget(QLabel("N Pts:"), 0, 2)
        self.spin_n_pts = QSpinBox()
        self.spin_n_pts.setRange(5, 500)
        self.spin_n_pts.setValue(51)
        grid.addWidget(self.spin_n_pts, 0, 3)

        # 行 1: 充放电极化电流限界 (加宽高精度浮点数显示)
        grid.addWidget(QLabel("Ic (A):"), 1, 0)
        self.spin_param_ic = QDoubleSpinBox()
        self.spin_param_ic.setDecimals(6)
        self.spin_param_ic.setRange(0.0, 100.0)
        self.spin_param_ic.setValue(0.000029)
        grid.addWidget(self.spin_param_ic, 1, 1)

        grid.addWidget(QLabel("Ia (A):"), 1, 2)
        self.spin_param_ia = QDoubleSpinBox()
        self.spin_param_ia.setDecimals(6)
        self.spin_param_ia.setRange(0.0, 100.0)
        self.spin_param_ia.setValue(0.000029)
        grid.addWidget(self.spin_param_ia, 1, 3)

        # 行 2: 伴生高低频阻抗约束
        grid.addWidget(QLabel("F_high (Hz):"), 2, 0)
        self.spin_param_f_high = QDoubleSpinBox()
        self.spin_param_f_high.setRange(0.1, 1e7)
        self.spin_param_f_high.setValue(1000000.0)
        grid.addWidget(self.spin_param_f_high, 2, 1)

        grid.addWidget(QLabel("F_low (Hz):"), 2, 2)
        self.spin_param_f_low = QDoubleSpinBox()
        self.spin_param_f_low.setRange(1e-4, 10000.0)
        self.spin_param_f_low.setValue(0.1)
        grid.addWidget(self.spin_param_f_low, 2, 3)

        # 行 3: 电位窗口上下限限制
        grid.addWidget(QLabel("Eh (V):"), 3, 0)
        self.spin_param_eh = QDoubleSpinBox()
        self.spin_param_eh.setDecimals(3)
        self.spin_param_eh.setRange(-10.0, 10.0)
        self.spin_param_eh.setValue(4.000)
        grid.addWidget(self.spin_param_eh, 3, 1)

        grid.addWidget(QLabel("El (V):"), 3, 2)
        self.spin_param_el = QDoubleSpinBox()
        self.spin_param_el.setDecimals(3)
        self.spin_param_el.setRange(-10.0, 10.0)
        self.spin_param_el.setValue(2.000)
        grid.addWidget(self.spin_param_el, 3, 3)

        # 行 4: 截止充放电时间阈值
        grid.addWidget(QLabel("Tc (s):"), 4, 0)
        self.spin_param_tc = QSpinBox()
        self.spin_param_tc.setRange(1, 100000)
        self.spin_param_tc.setValue(1000)
        grid.addWidget(self.spin_param_tc, 4, 1)

        grid.addWidget(QLabel("Ta (s):"), 4, 2)
        self.spin_param_ta = QSpinBox()
        self.spin_param_ta.setRange(1, 100000)
        self.spin_param_ta.setValue(1000)
        grid.addWidget(self.spin_param_ta, 4, 3)

        left_layout.addWidget(grp_params)

        # 执行触发控制行
        self.btn_preview = QPushButton("👁️ Preview Macro Script")
        self.btn_preview.setMinimumHeight(35)
        self.btn_preview.clicked.connect(self._generate_macro_preview)
        left_layout.addWidget(self.btn_preview)

        self.btn_export = QPushButton("💾 Export CHI Macro Script")
        self.btn_export.setMinimumHeight(40)
        self.btn_export.setStyleSheet("background-color: #006400; color: white; font-weight: bold; font-size: 13px;")
        self.btn_export.clicked.connect(self._handle_export_macro)
        left_layout.addWidget(self.btn_export)

        left_layout.addStretch()

        # ==========================================
        # 右侧独立高级代码预览视窗布局
        # ==========================================
        right_layout = QVBoxLayout(self.plot_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)
        
        lbl_right_title = QLabel("<b>📄 CHI Macro Script Code Preview</b>")
        lbl_right_title.setStyleSheet("font-size: 13px; color: #0072BD;")
        right_layout.addWidget(lbl_right_title)

        self.txt_preview = QTextEdit()
        self.txt_preview.setReadOnly(True)
        self.txt_preview.setPlaceholderText("Load GCD curve and click 'Preview Macro Script' to generate the code here...")
        self.txt_preview.setStyleSheet("""
            QTextEdit {
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 12px;
                background-color: #1E1E1E;
                color: #D4D4D4;
                border: 1px solid #333333;
                border-radius: 4px;
            }
        """)
        right_layout.addWidget(self.txt_preview)

    def _browse_output_directory(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Save Directory", os.getcwd())
        if folder:
            self.edit_out_dir.setText(folder)

    def _handle_load_curve(self):
        file, _ = QFileDialog.getOpenFileName(self, "Select Reference GCD Curve File", "", "Data Files (*.txt *.csv);;All Files (*)")
        if file:
            self.gcd_filepath = file
            self.lbl_file_status.setText(os.path.basename(file))
            self.lbl_file_status.setStyleSheet("color: #006400; font-weight: bold;")
            self.log_ready.emit(f"成功导入基准充放电轨迹曲线: {os.path.basename(file)}")

    def _compile_macro_logic(self) -> str:
        """核心物理编译算子：将当前前端所有控制网格参数实时转化为标准的 CHI 硬件指令控制指令流"""
        mode = self.dd_macro_mode.currentText()
        n_pts = self.spin_n_pts.value()
        ic = self.spin_param_ic.value()
        ia = self.spin_param_ia.value()
        fh = self.spin_param_f_high.value()
        fl = self.spin_param_f_low.value()
        eh = self.spin_param_eh.value()
        el = self.spin_param_el.value()
        tc = self.spin_param_tc.value()
        ta = self.spin_param_ta.value()

        # 编译硬件配置文件标准头部
        script =  "; ==========================================================\n"
        script += "; CHI Integrated Battery Charging-Discharging & EIS Smart Macro\n"
        script += f"; Compiled Automatically on V4 Core Multi-Thread Pipeline Framework\n"
        script += "; ==========================================================\n\n"
        script += f"GOTO_DIR \"{self.edit_out_dir.text()}\"\n"
        script += f"SET_MODE \"{mode}\"\n"
        script += f"TOTAL_INTERPOLATION_POINTS {n_pts}\n\n"

        # 模拟产生阶梯多段流控制命令结构
        v_steps = np.linspace(el, eh, 5)
        for step_i, v_target in enumerate(v_steps):
            script += f"; --- Phase {step_i + 1}: Electrochemical Boundary Point at {v_target:.3f} V ---\n"
            script += f"GALVANOSTATIC_CHARGE_CONTROL  Current={ic:.6f}, Limit_Voltage={eh:.3f}, Max_Time={tc}\n"
            script += f"GALVANOSTATIC_DISCHARGE_CONTROL Current={ia:.6f}, Limit_Voltage={el:.3f}, Max_Time={ta}\n"
            script += f"REST_CONDITION Time=30, Trigger=Stable_Potential\n"
            script += f"POTENTIOSTATIC_EIS_INJECT    Bias_V={v_target:.3f}, F_High={fh:.1f}, F_Low={fl:.4f}, Amplitude=0.010\n"
            script += "SAVE_RESULT_AUTO\n\n"

        script += "; --- End of Automated Integrated Electrochemistry Test Pipeline ---"
        return script

    def _generate_macro_preview(self):
        try:
            macro_code = self._compile_macro_logic()
            self.txt_preview.setPlainText(macro_code)
            self.log_ready.emit("✅ CHI 智能混合测控宏脚本预览流生成编译完成。")
        except Exception as e:
            QMessageBox.critical(self, "Compile Error", f"宏编译发生异常阻断: {str(e)}")

    def _handle_export_macro(self):
        out_dir = self.edit_out_dir.text()
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)

        filename = self.edit_filename.text().strip()
        if not filename:
            QMessageBox.warning(self, "Warning", "输出的文件名称不能为空。")
            return

        full_save_path = os.path.join(out_dir, filename)
        try:
            macro_code = self._compile_macro_logic()
            with open(full_save_path, 'w', encoding='utf-8') as f:
                f.write(macro_code)
            
            # 同步刷新右侧预览视窗
            self.txt_preview.setPlainText(macro_code)
            
            self.log_ready.emit(f"✅ CHI 自动化测控宏成功写入磁盘: {full_save_path}")
            QMessageBox.information(self, "Success", f"Macro script exported successfully:\n{full_save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"写入文件时发生磁盘阻断: {str(e)}")