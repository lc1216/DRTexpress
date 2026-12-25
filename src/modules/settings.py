# modules/settings.py
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QPushButton, 
                             QLabel, QComboBox, QGroupBox, QGridLayout, QSpinBox, QTextEdit)
from PyQt6.QtCore import QSettings, pyqtSignal

ORGANIZATION = "DRTexpress"
APPLICATION = "DRTexpress"
DEFAULT_THEME = "nordic"
DEFAULT_FONT = "Arial"
DEFAULT_FONT_SIZE = 11


def _settings(settings=None):
    return settings if settings is not None else QSettings(ORGANIZATION, APPLICATION)


def load_ui_preferences(settings=None) -> dict:
    """读取保存的全局外观设置（主题 / 字体 / 字号）；缺失或非法时回退默认值。

    早先这三项只存在内存里：关掉程序再打开就回到硬编码的 Nordic/Arial/11。
    """
    store = _settings(settings)
    try:
        size = int(store.value("appearance/size", DEFAULT_FONT_SIZE))
    except (TypeError, ValueError):
        size = DEFAULT_FONT_SIZE
    if not (9 <= size <= 22):
        size = DEFAULT_FONT_SIZE
    return {
        "theme": str(store.value("appearance/theme", DEFAULT_THEME) or DEFAULT_THEME),
        "font": str(store.value("appearance/font", DEFAULT_FONT) or DEFAULT_FONT),
        "size": size,
    }


def save_ui_preferences(theme: str, font_family: str, font_size: int, settings=None) -> None:
    """保存全局外观设置（QSettings：Windows 注册表 / 其它平台 ini）。"""
    store = _settings(settings)
    store.setValue("appearance/theme", str(theme))
    store.setValue("appearance/font", str(font_family))
    store.setValue("appearance/size", int(font_size))
    store.sync()


def load_view_preferences(settings=None) -> dict:
    """读取保存的绘图/视图设置（色标范围、轴范围、标签、曲线样式…）。

    值保持 QSettings 的原始类型（bool / float / str / 字符串列表）；缺失时返回空 dict，
    调用方按"缺键保持默认"处理，因此旧版本/从未保存过设置时行为不变。
    """
    store = _settings(settings)
    store.beginGroup("view")
    try:
        values = {}
        for key in store.childKeys():
            value = store.value(key)
            if isinstance(value, (list, tuple)):
                values[key] = [str(item) for item in value]
            else:
                values[key] = value
    finally:
        store.endGroup()
    return values


def save_view_preferences(values, settings=None) -> None:
    """保存绘图/视图设置（只写传入的键；值为 None 时删除该键）。"""
    store = _settings(settings)
    store.beginGroup("view")
    try:
        for key, value in dict(values or {}).items():
            if value is None:
                store.remove(key)
            elif isinstance(value, (list, tuple)):
                store.setValue(key, [str(item) for item in value])
            else:
                store.setValue(key, value)
    finally:
        store.endGroup()
    store.sync()


class ModSettings(QWidget):
    """全局视觉样式、高端学术主题色调与跨平台科学字体动态渲染管理中心"""
    theme_changed = pyqtSignal(str, str, int)  # 向上层框架路由样式变更信号: (qss_style, font_family, font_size)
    log_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.plot_panel = QWidget()  # 映射给右侧解耦视窗的空白占位容器
        self._init_ui()
        self._restore_preferences()

    def _restore_preferences(self):
        """把上次保存的主题/字体/字号回填到控件（让面板与启动外观一致）。"""
        prefs = load_ui_preferences()
        theme_index = self.dd_theme.findData(prefs["theme"])
        if theme_index != -1:
            self.dd_theme.setCurrentIndex(theme_index)
        family = prefs["font"]
        for index in range(self.dd_font.count()):
            if self.dd_font.itemText(index).split("(")[0].strip() == family:
                self.dd_font.setCurrentIndex(index)
                break
        self.spin_size.setValue(int(prefs["size"]))

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # 主视窗样式配置格栅
        grp_style = QGroupBox("Appearance Styling")
        grid = QGridLayout(grp_style)
        grid.setSpacing(10)

        # 1. 10 种学术/科技主题色调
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
        
        # 默认选中 Nordic Frost (北欧极简冷白)
        nordic_index = self.dd_theme.findData("nordic")
        if nordic_index != -1:
            self.dd_theme.setCurrentIndex(nordic_index)
        grid.addWidget(self.dd_theme, 0, 1)

        # 2. 科学字库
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
        self.dd_font.setCurrentText("Arial (现代无衬线高可读)")
        grid.addWidget(self.dd_font, 1, 1)

        # 3. 字体字号控制行
        grid.addWidget(QLabel("<b>Font Size:</b>"), 2, 0)
        self.spin_size = QSpinBox()
        self.spin_size.setRange(9, 22)
        self.spin_size.setValue(11)
        grid.addWidget(self.spin_size, 2, 1)

        layout.addWidget(grp_style)

        # 全局样式渲染一键提交控制键
        self.btn_apply = QPushButton("✨ Apply Global Styling")
        self.btn_apply.setMinimumHeight(36)
        self.btn_apply.setStyleSheet("background-color: #5E81AC; color: white; font-weight: bold; font-size: 13px; border-radius: 4px;")
        self.btn_apply.clicked.connect(self._handle_styling_application)
        layout.addWidget(self.btn_apply)

        layout.addStretch()
        
        # 右侧占位视窗说明图层
        right_lay = QVBoxLayout(self.plot_panel)
        self.txt_info = QTextEdit()
        self.txt_info.setReadOnly(True)
        self.txt_info.setPlainText(
            "🎨 Global Theme & Font Management Engine Active.\n\n"
            "支持一键下发 10×10 种全样式矩阵重新编译。系统会自动将样式覆盖传导给主视窗路由（MainRouter），"
            "确保各子计算模块的代码文本编辑器、控制格栅及底层系统输出日志同步完成渲染变换。"
        )
        self.txt_info.setStyleSheet("background-color: transparent; border: none; color: gray; font-size: 12px;")
        right_lay.addWidget(self.txt_info)

    @staticmethod
    def _compile_qss(theme_key: str) -> str:
        """核心色带编译算子：使用 relative em 与自适应 margin 防止挤压与溢出 Bug"""
        theme_colors = {
            "nordic": {
                "bg": "#ECEFF4", "fg": "#2E3440", "border": "#D8DEE9",
                "accent": "#5E81AC", "input_bg": "#FFFFFF", "btn_bg": "#E5E9F0",
                "btn_fg": "#2E3440", "btn_hover": "#D8DEE9"
            },
            "dark": {
                "bg": "#1E1E1E", "fg": "#D4D4D4", "border": "#3A3A3A",
                "accent": "#569CD6", "input_bg": "#252526", "btn_bg": "#333333",
                "btn_fg": "#FFFFFF", "btn_hover": "#444444"
            },
            "ocean": {
                "bg": "#0F1A24", "fg": "#E0EBF5", "border": "#1F3D4D",
                "accent": "#4FC3F7", "input_bg": "#162636", "btn_bg": "#162D3D",
                "btn_fg": "#A6D2F5", "btn_hover": "#1F3D52"
            },
            "light": {
                "bg": "#F5F5F5", "fg": "#000000", "border": "#CCCCCC",
                "accent": "#0072BD", "input_bg": "#FFFFFF", "btn_bg": "#E0E0E0",
                "btn_fg": "#000000", "btn_hover": "#D5D5D5"
            },
            "graphite": {
                "bg": "#2D2D30", "fg": "#F5F5F5", "border": "#434346",
                "accent": "#007ACC", "input_bg": "#333337", "btn_bg": "#3E3E42",
                "btn_fg": "#FFFFFF", "btn_hover": "#505054"
            },
            "emerald": {
                "bg": "#0B1D12", "fg": "#E2F0E7", "border": "#1B3B24",
                "accent": "#4CAF50", "input_bg": "#122819", "btn_bg": "#122E1B",
                "btn_fg": "#8CE0A7", "btn_hover": "#19462B"
            },
            "purple": {
                "bg": "#130F26", "fg": "#F1EDFA", "border": "#2B1F54",
                "accent": "#9C27B0", "input_bg": "#1C1738", "btn_bg": "#201743",
                "btn_fg": "#C5B3FA", "btn_hover": "#2D205E"
            },
            "solarized": {
                "bg": "#FDF6E3", "fg": "#586E75", "border": "#93A1A1",
                "accent": "#268BD2", "input_bg": "#EEE8D5", "btn_bg": "#EEE8D5",
                "btn_fg": "#586E75", "btn_hover": "#E0D9C5"
            },
            "crimson": {
                "bg": "#1E0A0C", "fg": "#F7E9EA", "border": "#4D1418",
                "accent": "#E91E63", "input_bg": "#2A0E11", "btn_bg": "#3D1013",
                "btn_fg": "#F0A3A7", "btn_hover": "#521419"
            },
            "dracula": {
                "bg": "#282A36", "fg": "#F8F8F2", "border": "#44475A",
                "accent": "#BD93F9", "input_bg": "#343746", "btn_bg": "#44475A",
                "btn_fg": "#50FA7B", "btn_hover": "#6272A4"
            }
        }

        c = theme_colors.get(theme_key, theme_colors["nordic"])

        qss = f"""
        QWidget {{
            font-family: __FONT_PLACEHOLDER__;
            font-size: __SIZE_PLACEHOLDER__px;
            color: {c['fg']};
            background-color: {c['bg']};
        }}
        QGroupBox {{
            border: 1px solid {c['border']};
            border-radius: 6px;
            margin-top: 1.1em;
            padding: 8px 4px 4px 4px;
            font-weight: bold;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 0 4px;
            left: 8px;
            color: {c['accent']};
        }}
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
            border: 1px solid {c['border']};
            border-radius: 4px;
            padding: 2px 4px;
            min-height: 1.3em;
            background-color: {c['input_bg']};
            color: {c['fg']};
        }}
        QComboBox::drop-down {{
            subcontrol-origin: padding;
            subcontrol-position: top right;
            width: 18px;
            border-left-width: 0px;
        }}
        QPushButton {{
            background-color: {c['btn_bg']};
            border: 1px solid {c['border']};
            border-radius: 4px;
            padding: 4px 8px;
            min-height: 1.3em;
            color: {c['btn_fg']};
            font-weight: bold;
        }}
        QPushButton:hover {{
            background-color: {c['btn_hover']};
        }}
        QTextEdit, QPlainTextEdit {{
            background-color: {c['input_bg']};
            border: 1px solid {c['border']};
            border-radius: 4px;
            color: {c['fg']};
        }}
        """
        return qss

    @staticmethod
    def get_theme_qss(theme_key: str, font_family: str, font_size: int) -> str:
        compiled_qss = ModSettings._compile_qss(theme_key)
        compiled_qss = compiled_qss.replace("__FONT_PLACEHOLDER__", f"'{font_family}'")
        compiled_qss = compiled_qss.replace("__SIZE_PLACEHOLDER__", str(font_size))
        return compiled_qss

    def _handle_styling_application(self):
        theme_key = self.dd_theme.currentData()
        
        font_raw = self.dd_font.currentText()
        font_family = font_raw.split("(")[0].strip()
        font_size = self.spin_size.value()

        compiled_qss = ModSettings.get_theme_qss(theme_key, font_family, font_size)

        save_ui_preferences(theme_key, font_family, font_size)
        self.theme_changed.emit(compiled_qss, font_family, font_size)
        self.log_ready.emit(f"✅ 全局视觉引擎完成动态重构。色带: {theme_key} | 科学字库: {font_family} | 基础字号: {font_size}pt")
