# modules/settings.py
import sys
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QComboBox, QGroupBox, QGridLayout, QSpinBox, QTextEdit)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QFont, QFontDatabase

# 【已修复】类名变更为 ModSettings，移除所有 Global 冗余词汇
class ModSettings(QWidget):
    """全局视觉样式、高端学术主题色调与跨平台科学字体动态渲染管理中心"""
    theme_changed = pyqtSignal(str, str, int)  # 向上层框架路由样式变更信号: (qss_style, font_family, font_size)
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.plot_panel = QWidget()  # 映射给右侧解耦视窗的空白占位容器
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # 主视窗样式配置格栅
        grp_style = QGroupBox("Appearance Styling")
        grid = QGridLayout(grp_style)
        grid.setSpacing(10)

        # 1. 扩容至 10 种国际主流高档学术/科技主题色调
        grid.addWidget(QLabel("<b>Render Theme:</b>"), 0, 0)
        self.dd_theme = QComboBox()
        self.dd_theme.addItem("Classic Dark (极客深邃暗夜)", "dark")
        self.dd_theme.addItem("Ocean Blue (前沿海洋电化学)", "ocean")
        self.dd_theme.addItem("Matlab Light (经典工程学术明亮)", "light")
        self.dd_theme.addItem("Graphite Gray (高冷工业石墨灰)", "graphite")
        self.dd_theme.addItem("Emerald Green (绿色新能源化学)", "emerald")
        self.dd_theme.addItem("Cyber Purple (赛博数智深紫)", "purple")
        self.dd_theme.addItem("Solarized Cream (舒适护眼太阳复古暖偏黄)", "solarized")
        self.dd_theme.addItem("Nordic Frost (北欧极简冷白)", "nordic")
        self.dd_theme.addItem("Crimson Academic (顶刊严肃深红)", "crimson")
        self.dd_theme.addItem("Dracula High-Contrast (高对比炫彩暗黑)", "dracula")
        
        # 默认高亮对齐主程序的海洋蓝
        self.dd_theme.setCurrentIndex(1)
        grid.addWidget(self.dd_theme, 0, 1)

        # 2. 扩容至 10 种跨平台高度优化、适合代码/图表/日志阅读的科学字库
        grid.addWidget(QLabel("<b>Global Font:</b>"), 1, 0)
        self.dd_font = QComboBox()
        scientific_fonts = [
            "Segoe UI (Qt Standard 默认系统)",
            "Consolas (学术等宽首选)",
            "Courier New (经典等宽)",
            "Arial (现代无衬线高可读)",
            "Helvetica (顶刊正文工业无衬线)",
            "Times New Roman (经典学术正文衬线)",
            "Cambria (高清晰科学排版衬线)",
            "Georgia (优雅复古学术衬线)",
            "Fira Code (现代程序员带连字等宽)",
            "JetBrains Mono (极舒等宽字库)"
        ]
        self.dd_font.addItems(scientific_fonts)
        # 默认选中现代无衬线高可读 Arial
        self.dd_font.setCurrentText("Arial (现代无衬线高可读)")
        grid.addWidget(self.dd_font, 1, 1)

        # 3. 字体字号控制行
        grid.addWidget(QLabel("<b>Font Size:</b>"), 2, 0)
        self.spin_size = QSpinBox()
        self.spin_size.setRange(9, 22)
        self.spin_size.setValue(11)
        grid.addWidget(self.spin_size, 2, 1)

        layout.addWidget(grp_style)

        # 全局全局样式渲染一键提交控制键
        self.btn_apply = QPushButton("✨ Apply Global Styling")
        self.btn_apply.setMinimumHeight(40)
        self.btn_apply.setStyleSheet("background-color: #D95319; color: white; font-weight: bold; font-size: 13px;")
        self.btn_apply.clicked.connect(self._handle_styling_application)
        layout.addWidget(self.btn_apply)

        layout.addStretch()
        
        # 为了符合工作站解耦架构，右侧占位视窗内部刷入精美的使用说明图层
        right_lay = QVBoxLayout(self.plot_panel)
        self.txt_info = QTextEdit()
        self.txt_info.setReadOnly(True)
        self.txt_info.setPlainText(
            "🎨 Global Theme & Font Management Engine Active.\n\n"
            "支持一键下发 10×10 种全样式矩阵重新编译。系统会自动将样式覆盖传导给主视窗路由（MainRouter），"
            "确保各子计算模块（Single / Batch Pipeline / Macro Generator）的代码文本编辑器、"
            "控制格栅及底层系统输出日志同步完成渲染变换。"
        )
        self.txt_info.setStyleSheet("background-color: transparent; border: none; color: gray; font-size: 12px;")
        right_lay.addWidget(self.txt_info)

    @staticmethod
    def _compile_qss(theme_key: str) -> str:
        """核心色带编译算子：在底层构建 10 种完全独立的高端 QSS 样式控制表"""
        base_widget = "QWidget { font-family: __FONT_PLACEHOLDER__; font-size: __SIZE_PLACEHOLDER__px; "
        
        if theme_key == "dark":
            return base_widget + "background-color: #1E1E1E; color: #D4D4D4; } QGroupBox { border: 1px solid #3A3333; margin-top: 1ex; font-weight: bold; } QPushButton { background-color: #333333; border: 1px solid #555555; padding: 5px; color: white; } QPushButton:hover { background-color: #444444; }"
        elif theme_key == "ocean":
            return base_widget + "background-color: #0F1A24; color: #E0EBF5; } QGroupBox { border: 1px solid #1F3D4D; font-weight: bold; } QPushButton { background-color: #162D3D; border: 1px solid #2C5675; padding: 5px; color: #A6D2F5; } QPushButton:hover { background-color: #1F3D52; }"
        elif theme_key == "light":
            return base_widget + "background-color: #F5F5F5; color: #000000; } QGroupBox { border: 1px solid #CCCCCC; font-weight: bold; } QPushButton { background-color: #E0E0E0; border: 1px solid #B0B0B0; padding: 5px; color: black; } QPushButton:hover { background-color: #D5D5D5; }"
        elif theme_key == "graphite":
            return base_widget + "background-color: #2D2D30; color: #F5F5F5; } QGroupBox { border: 1px solid #434346; font-weight: bold; } QPushButton { background-color: #3E3E42; border: 1px solid #555557; padding: 5px; color: white; } QPushButton:hover { background-color: #505054; }"
        elif theme_key == "emerald":
            return base_widget + "background-color: #0B1D12; color: #E2F0E7; } QGroupBox { border: 1px solid #1B3B24; font-weight: bold; } QPushButton { background-color: #122E1B; border: 1px solid #245C36; padding: 5px; color: #8CE0A7; } QPushButton:hover { background-color: #19462B; }"
        elif theme_key == "purple":
            return base_widget + "background-color: #130F26; color: #F1EDFA; } QGroupBox { border: 1px solid #2B1F54; font-weight: bold; } QPushButton { background-color: #201743; border: 1px solid #41328A; padding: 5px; color: #C5B3FA; } QPushButton:hover { background-color: #2D205E; }"
        elif theme_key == "solarized":
            return base_widget + "background-color: #FDF6E3; color: #586E75; } QGroupBox { border: 1px solid #93A1A1; font-weight: bold; } QPushButton { background-color: #EEE8D5; border: 1px solid #93A1A1; padding: 5px; color: #586E75; } QPushButton:hover { background-color: #E0D9C5; }"
        elif theme_key == "nordic":
            return base_widget + "background-color: #ECEFF4; color: #2E3440; } QGroupBox { border: 1px solid #D8DEE9; font-weight: bold; } QPushButton { background-color: #E5E9F0; border: 1px solid #D8DEE9; padding: 5px; color: #2E3440; } QPushButton:hover { background-color: #D8DEE9; }"
        elif theme_key == "crimson":
            return base_widget + "background-color: #1E0A0C; color: #F7E9EA; } QGroupBox { border: 1px solid #4D1418; font-weight: bold; } QPushButton { background-color: #3D1013; border: 1px solid #731A20; padding: 5px; color: #F0A3A7; } QPushButton:hover { background-color: #521419; }"
        elif theme_key == "dracula":
            return base_widget + "background-color: #282A36; color: #F8F8F2; } QGroupBox { border: 1px solid #44475A; font-weight: bold; } QPushButton { background-color: #44475A; border: 1px solid #6272A4; padding: 5px; color: #50FA7B; } QPushButton:hover { background-color: #6272A4; color: #F8F8F2; }"
        return ""

    # 【新增静态公共方法】允许主程序无实例直接调用编译，保障系统初始化流程健全
    @staticmethod
    def get_theme_qss(theme_key: str, font_family: str, font_size: int) -> str:
        compiled_qss = ModSettings._compile_qss(theme_key)
        compiled_qss = compiled_qss.replace("__FONT_PLACEHOLDER__", f"'{font_family}'")
        compiled_qss = compiled_qss.replace("__SIZE_PLACEHOLDER__", str(font_size))
        return compiled_qss

    def _handle_styling_application(self):
        theme_key = self.dd_theme.currentData()
        
        # 清洗提取真实的字体族名称（截断括号和说明文字）
        font_raw = self.dd_font.currentText()
        font_family = font_raw.split(" ")[0].strip()
        font_size = self.spin_size.value()

        # 生成动态替换后的精准 QSS 全控制代码块
        compiled_qss = ModSettings.get_theme_qss(theme_key, font_family, font_size)

        # 向上级总控框架（main.py 中的路由槽）抛出统一对齐的多元信号，全范围刷新
        self.theme_changed.emit(compiled_qss, font_family, font_size)
        self.log_ready.emit(f"✅ 全局视觉引擎完成动态重构。色带: {theme_key} | 科学字库: {font_family} | 基础字号: {font_size}pt")