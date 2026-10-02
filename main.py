# main.py
import sys
import traceback
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, 
                             QVBoxLayout, QStackedWidget, QTextEdit, QSplitter, 
                             QLabel, QComboBox, QScrollArea, QFrame)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from modules.drt_single import ModDrtSingle
from modules.drt_batch import ModDrtBatch
from modules.chi_macro import ModChiMacro
from modules.insitu_gcd import ModInSituGcd  # 导入原位 GCD 重构新模块
from modules.settings import ModSettings


class SafeApplication(QApplication):
    """异常安全外壳：把"槽函数抛异常 → 整个程序 abort"降级为"记一条日志，继续运行"。

    PyQt6 中槽函数里未捕获的 Python 异常会让进程直接以 0xC0000409 终止，用户会
    丢失所有未导出的结果。实测在 notify() 里 try/except 拦不住（PyQt 在槽包装器
    内部就进入终止流程），有效的是官方文档所述的 sys.excepthook：只要钩子自己不
    退出，程序就能接着跑。
    """

    def __init__(self, argv):
        super().__init__(argv)
        self.caught_exceptions = []
        self.error_reporter = None  # 可注入：通常指向主窗口的 log_msg
        self._previous_excepthook = sys.excepthook
        sys.excepthook = self._handle_uncaught

    def _handle_uncaught(self, exc_type, exc_value, exc_tb):
        self.report_exception(exc_value)

    def report_exception(self, exc: BaseException):
        self.caught_exceptions.append(exc)
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        if self.error_reporter is not None:
            try:
                self.error_reporter(
                    f"❌ 界面操作异常（已拦截，程序继续运行）: {type(exc).__name__}: {exc}"
                )
            except Exception:
                pass

    def restore_excepthook(self):
        """恢复安装前的异常钩子（供测试/嵌入方显式调用）。"""
        sys.excepthook = self._previous_excepthook


class WorkstationPlatform(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pro Electrochemical Workstation Assistant (Modular Core V4)")
        self.setMinimumSize(960, 600)
        self.resize(1350, 880)
        self.module_cache = {}
        
        # 默认加载 Nordic Frost (北欧极简冷白) 主题
        initial_qss = ModSettings.get_theme_qss("nordic", "Arial", 11)
        self._apply_global_theme(initial_qss, "Arial", 11)
        
        self._init_ui()
        self.nav_combo.setCurrentIndex(0)
        self._handle_navigation(0)

    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        sidebar = QWidget()
        sidebar.setMinimumWidth(320)
        sidebar.setMaximumWidth(450)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(8)
        
        lbl_nav = QLabel("<b>MODULE NAVIGATION ROUTER</b>")
        lbl_nav.setStyleSheet("color: #5E81AC; font-size: 13px;")
        sidebar_layout.addWidget(lbl_nav)
        
        self.nav_combo = QComboBox()
        self.nav_combo.setStyleSheet("font-weight: bold; padding: 4px;")
        
        # 按照需求：将原位 GCD 模块注册在 Settings 模块正上方
        self.routes = [
            ("🔍 Advanced Single DRT Analysis", ModDrtSingle),
            ("⚡ EIS-DRT Batch Pipeline", ModDrtBatch),
            ("📄 CHI Smart Macro Generator", ModChiMacro),
            ("🔋 In-Situ EIS-GCD Curve Reconstructor", ModInSituGcd),
            ("⚙️ Global UI Settings", ModSettings)
        ]
        
        for route_name, _ in self.routes:
            self.nav_combo.addItem(route_name)
            
        self.nav_combo.currentIndexChanged.connect(self._handle_navigation)
        sidebar_layout.addWidget(self.nav_combo)
        
        self.stack_controls = QStackedWidget()
        
        scroll_controls = QScrollArea()
        scroll_controls.setWidgetResizable(True)
        scroll_controls.setFrameShape(QFrame.Shape.NoFrame)
        scroll_controls.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_controls.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll_controls.setWidget(self.stack_controls)
        
        sidebar_layout.addWidget(scroll_controls)
        
        self.lbl_log = QLabel("<b>System Platform Logs:</b>")
        sidebar_layout.addWidget(self.lbl_log)
        
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(130)
        self.txt_log.setObjectName("sysLogsBox")
        self.txt_log.setStyleSheet("QTextEdit#sysLogsBox { border: 1px solid #D8DEE9; border-radius: 4px; }")
        self.txt_log.setText("> Workstation framework fully decoupled. Nordic engine active.")
        sidebar_layout.addWidget(self.txt_log)
        
        self.stack_plots = QStackedWidget()
        
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(sidebar)
        splitter.addWidget(self.stack_plots)
        splitter.setSizes([400, 950])
        main_layout.addWidget(splitter)

    def _handle_navigation(self, index: int):
        if index < 0 or index >= len(self.routes): return
        route_name, module_class = self.routes[index]
        
        show_logs = "Global UI Settings" not in route_name
        self.lbl_log.setVisible(show_logs)
        self.txt_log.setVisible(show_logs)
            
        if index not in self.module_cache:
            self.log_msg(f"正在按需解包并实例化业务模块: {route_name}...")
            instance = module_class()
            
            if hasattr(instance, 'log_ready'):
                instance.log_ready.connect(self.log_msg)
            if "Global UI Settings" in route_name and hasattr(instance, 'theme_changed'):
                instance.theme_changed.connect(self._apply_global_theme)
                
            self.stack_controls.addWidget(instance)
            self.stack_plots.addWidget(instance.plot_panel)
            self.module_cache[index] = instance
            
        self.stack_controls.setCurrentWidget(self.module_cache[index])
        self.stack_plots.setCurrentWidget(self.module_cache[index].plot_panel)

    def _apply_global_theme(self, qss: str, font_family: str, font_size: int):
        app = QApplication.instance()
        if app:
            font = QFont(font_family, font_size)
            app.setFont(font)
            app.setStyleSheet(qss)

    def log_msg(self, msg: str):
        self.txt_log.append(f"> {msg}")
        scrollbar = self.txt_log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

def main(argv=None) -> int:
    """程序入口（`pip install -e .` 之后可直接运行 `drtexpress`）。"""
    app = SafeApplication(sys.argv if argv is None else list(argv))
    window = WorkstationPlatform()
    app.error_reporter = window.log_msg  # 被拦截的异常直接进平台日志
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())