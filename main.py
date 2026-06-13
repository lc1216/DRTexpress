# main.py
import sys
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, 
                             QVBoxLayout, QStackedWidget, QTextEdit, QSplitter, QLabel, QComboBox)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

# 全方位动态挂载解耦路由
from modules.drt_single import ModDrtSingle
from modules.drt_batch import ModDrtBatch
from modules.chi_macro import ModChiMacro
# 【已修复】严格遵循非 global 命名规范，导入 settings 模块
from modules.settings import ModSettings

class WorkstationPlatform(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pro Electrochemical Workstation Assistant (Modular Core V4)")
        self.resize(1350, 880)
        self.module_cache = {}
        
        # 【已修复】改用 ModSettings 的静态主题编译算子，完美初始化前沿海洋电化学(ocean)蓝色主题
        initial_qss = ModSettings.get_theme_qss("ocean", "Arial", 11)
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
        
        # 左侧边模块切换控制面板
        sidebar = QWidget()
        sidebar.setMinimumWidth(380); sidebar.setMaximumWidth(450)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        
        lbl_nav = QLabel("<b>MODULE NAVIGATION ROUTER</b>")
        lbl_nav.setStyleSheet("color: #0072BD; font-size: 13px;")
        sidebar_layout.addWidget(lbl_nav)
        
        self.nav_combo = QComboBox()
        self.nav_combo.setStyleSheet("font-size: 13px; font-weight: bold; padding: 5px;")
        
        # 【已修复】路由完全对齐新类名 ModSettings
        self.routes = [
            ("🔍 Advanced Single DRT Analysis", ModDrtSingle),
            ("⚡ EIS-DRT Batch Pipeline Pipeline", ModDrtBatch),
            ("📄 CHI Smart Macro Generator", ModChiMacro),
            ("⚙️ Global UI Settings", ModSettings)
        ]
        
        for route_name, _ in self.routes:
            self.nav_combo.addItem(route_name)
            
        self.nav_combo.currentIndexChanged.connect(self._handle_navigation)
        sidebar_layout.addWidget(self.nav_combo)
        
        self.stack_controls = QStackedWidget()
        sidebar_layout.addWidget(self.stack_controls)
        
        self.lbl_log = QLabel("<b>System Platform Logs:</b>")
        sidebar_layout.addWidget(self.lbl_log)
        
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(150)
        self.txt_log.setObjectName("sysLogsBox")
        self.txt_log.setStyleSheet("QTextEdit#sysLogsBox { border: 1px solid #7F8C8D; border-radius: 4px; }")
        self.txt_log.setText("> Workstation framework fully decoupled. Standard core active.")
        sidebar_layout.addWidget(self.txt_log)
        
        # 右侧独立的高性能数据渲染栈
        self.stack_plots = QStackedWidget()
        
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(sidebar)
        splitter.addWidget(self.stack_plots)
        splitter.setSizes([420, 930])
        main_layout.addWidget(splitter)

    def _handle_navigation(self, index: int):
        if index < 0 or index >= len(self.routes): return
        route_name, module_class = self.routes[index]
        
        show_logs = "Global UI Settings" not in route_name
        self.lbl_log.setVisible(show_logs); self.txt_log.setVisible(show_logs)
            
        if index not in self.module_cache:
            self.log_msg(f"正在按需解包并实例化业务模块: {route_name}...")
            instance = module_class()
            
            if hasattr(instance, 'log_ready'):
                instance.log_ready.connect(self.log_msg)
            # 【已修复】将旧的 theme_updated 信号监听修改为匹配 settings.py 真实的 theme_changed 信号
            if "Global UI Settings" in route_name and hasattr(instance, 'theme_changed'):
                instance.theme_changed.connect(self._apply_global_theme)
                
            self.stack_controls.addWidget(instance)
            self.stack_plots.addWidget(instance.plot_panel)
            self.module_cache[index] = instance
            
        self.stack_controls.setCurrentWidget(self.module_cache[index])
        self.stack_plots.setCurrentWidget(self.module_cache[index].plot_panel)

    # 【已修复】修改接收参数签名，完美适配 theme_changed 发射的 (qss, font_family, font_size) 多元控制参数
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

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = WorkstationPlatform()
    window.show()
    sys.exit(app.exec())