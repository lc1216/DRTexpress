# main.py
import logging
import sys
import traceback
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, 
                             QVBoxLayout, QStackedWidget, QTextEdit, QSplitter, 
                             QLabel, QComboBox, QScrollArea, QFrame)
from PyQt6.QtCore import QSettings, QTimer, Qt
from PyQt6.QtGui import QFont

from modules.drt_single import ModDrtSingle
from modules.drt_batch import ModDrtBatch
from modules.circuit_fit import ModCircuitFit
from modules.chi_macro import ModChiMacro
from modules.insitu_gcd import ModInSituGcd  # 导入原位 GCD 重构新模块
from modules.settings import ModSettings, load_ui_preferences

_LOGGER = logging.getLogger(__name__)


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
            except Exception as report_exc:      # noqa: BLE001
                # 报告通道本身也可能坏（比如界面已销毁）；traceback 已经打到 stderr，
                # 这里只把二次失败记下来，不要静默吞掉
                print(f"[safety-net] 上报异常失败: {report_exc!r}", file=sys.stderr)

    def restore_excepthook(self):
        """恢复安装前的异常钩子（供测试/嵌入方显式调用）。"""
        sys.excepthook = self._previous_excepthook


SIDEBAR_MAX_WIDTH = 560   # 侧栏宽度上限（控件区实测需要 ~530 px）


def _compact_combos(widget):
    """让下拉框的**最小**宽度不再由最长条目决定。

    QComboBox 默认 minimumSizeHint == sizeHint == 最长条目宽度，于是
    "Marginalized Lambda (Evidence)" 这类长条目把整个左侧栏的最小宽度撑到 730 px，
    而侧栏上限是 450 px —— 结果是右侧控件被裁掉、用户够不到（实测过的界面缺陷）。
    改为 AdjustToMinimumContentsLengthWithIcon 后最小宽度按内容长度算，下拉展开仍显示完整文字。
    """
    for combo in widget.findChildren(QComboBox):
        combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        combo.setMinimumContentsLength(10)
        # 实测：QComboBox.minimumSizeHint() 不随 sizeAdjustPolicy 变化（仍等于最长条目宽度），
        # 但显式的最小宽度会被布局采用，所以这一行才是真正起作用的那句。
        combo.setMinimumWidth(96)

    # 长文本标签（状态行、说明）允许换行：QLabel 的最小宽度默认等于整行文字宽度，
    # 换行后最小宽度退化为最长单词，面板才可能放进侧栏。
    for label in widget.findChildren(QLabel):
        if len(label.text()) > 24:
            label.setWordWrap(True)

    # 把内容需求写成**显式最小宽度**：这样视口更窄时滚动区会出现横向滚动条，
    # 而不是把面板挤压、把控件内部裁掉（用户看到的"控件折叠看不见"就是这个）。
    # 注意用 layout().minimumSize()，不要用 widget.minimumSizeHint()：
    # 后者在构造期仍是未压缩的旧值（实测 730），会把侧栏挤到 326 px。
    # 构造期 layout.minimumSize() 仍是未压缩的旧值（实测 730），因此在**显示之后**
    # 再按当时的 minimumSizeHint 设显式最小宽度，并封顶到侧栏上限：
    # 放得下就完全不裁切；确实放不下时由滚动区的横向滚动条保证可达。
    def _apply_floor():
        need = max(360, widget.minimumSizeHint().width())
        widget.setMinimumWidth(min(SIDEBAR_MAX_WIDTH, need))

    QTimer.singleShot(0, _apply_floor)


class WorkstationPlatform(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pro Electrochemical Workstation Assistant (Modular Core V4)")
        self.setMinimumSize(960, 600)
        self.resize(1350, 880)
        self.module_cache = {}
        
        # 读取上次保存的主题/字体/字号（没有记录时回退 Nordic / Arial / 11）
        prefs = load_ui_preferences()
        initial_qss = ModSettings.get_theme_qss(prefs["theme"], prefs["font"], prefs["size"])
        self._apply_global_theme(initial_qss, prefs["font"], prefs["size"])
        
        self._init_ui()
        self._restore_window_state()
        self.nav_combo.setCurrentIndex(0)
        self._handle_navigation(0)

    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        sidebar = QWidget()
        sidebar.setMinimumWidth(340)
        # 控件区实测最小宽度：单谱 ≈529、原位 ≈519、批量 ≈488 px。
        # 上限取 560 让内容默认放得下（窗口本来就有一千多像素），
        # 同时保留横向滚动兜底，窗口很小时仍能到达每个控件。
        sidebar.setMaximumWidth(SIDEBAR_MAX_WIDTH)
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
            ("🔌 EIS Equivalent Circuit Fitting", ModCircuitFit),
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
        # 面板填满视口；内容需要的宽度由 _compact_combos 设成**显式最小宽度**，
        # 视口比它窄时滚动区会如实出现横向滚动条 —— 保证任何窗口尺寸下控件都可达。
        scroll_controls.setWidgetResizable(True)
        scroll_controls.setFrameShape(QFrame.Shape.NoFrame)
        # 兜底：万一某模块内容仍超宽，允许水平滚动；
        # 否则超出的控件会被永久裁掉、用户根本够不到（实测过的界面缺陷）
        scroll_controls.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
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
        # 初始就把侧栏给足：构造期窗口还是默认尺寸，setSizes 会被等比压缩，
        # 因此等显示之后再设一次（否则用户一进来看到的就是被裁掉一半的控件区）。
        splitter.setSizes([560, 1100])
        self._splitter = splitter
        saved_splitter = QSettings("DRTexpress", "DRTexpress").value("window/splitter")
        if saved_splitter is not None:
            QTimer.singleShot(0, lambda: splitter.restoreState(saved_splitter))
        else:
            QTimer.singleShot(0, lambda: splitter.setSizes([560, 1100]))
        main_layout.addWidget(splitter)

    def _restore_window_state(self):
        store = QSettings("DRTexpress", "DRTexpress")
        geometry = store.value("window/geometry")
        if geometry is not None:
            try:
                self.restoreGeometry(geometry)
            except Exception as exc:        # noqa: BLE001 - 旧版 Qt 保存的几何数据可能不可用
                _LOGGER.debug("恢复窗口几何失败（忽略）：%s", exc)

    def closeEvent(self, event):
        """保存窗口几何与左右分隔条位置（下次启动恢复）。"""
        store = QSettings("DRTexpress", "DRTexpress")
        try:
            store.setValue("window/geometry", self.saveGeometry())
            if hasattr(self, "_splitter"):
                store.setValue("window/splitter", self._splitter.saveState())
            for instance in getattr(self, "module_cache", {}).values():
                shutdown = getattr(instance, "shutdown", None)
                if callable(shutdown):
                    shutdown()
                save_view = getattr(instance, "save_view_settings", None)
                if callable(save_view):
                    save_view()
            store.sync()
        except Exception as exc:            # noqa: BLE001 - 关闭阶段写设置失败不应阻止退出
            _LOGGER.debug("保存窗口状态失败（忽略）：%s", exc)
        super().closeEvent(event)

    def _handle_navigation(self, index: int):
        if index < 0 or index >= len(self.routes): return
        route_name, module_class = self.routes[index]
        
        show_logs = "Global UI Settings" not in route_name
        self.lbl_log.setVisible(show_logs)
        self.txt_log.setVisible(show_logs)
            
        if index not in self.module_cache:
            self.log_msg(f"正在按需解包并实例化业务模块: {route_name}...")
            instance = module_class()
            # 恢复上次保存的绘图/视图设置（目前只有批量模块实现了该方法）
            restore = getattr(instance, "restore_view_settings", None)
            if callable(restore):
                restore()
            
            if hasattr(instance, 'log_ready'):
                instance.log_ready.connect(self.log_msg)
            if "Global UI Settings" in route_name and hasattr(instance, 'theme_changed'):
                instance.theme_changed.connect(self._apply_global_theme)
                
            self.stack_controls.addWidget(instance)
            self.stack_plots.addWidget(instance.plot_panel)
            self.module_cache[index] = instance
            _compact_combos(instance)
            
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
