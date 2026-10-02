import os
import sys
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class ColumnSwapperApp(QMainWindow):

  def __init__(self):
    super().__init__()
    self.initUI()

  def initUI(self):
    self.setWindowTitle("TXT 两列数据互换工具 - Control Panel")
    self.resize(1050, 680)

    # 界面整体美化 QSS 样式表
    self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f7fa;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #dcdfe6;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #2c3e50;
            }
            QLineEdit, QComboBox {
                border: 1px solid #dcdfe6;
                border-radius: 4px;
                padding: 6px;
                background-color: #fafafa;
                font-size: 13px;
            }
            QLineEdit:focus, QComboBox:focus {
                border: 1px solid #409eff;
                background-color: #ffffff;
            }
            QPushButton {
                background-color: #409eff;
                color: white;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 13px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #66b1ff;
            }
            QPushButton:pressed {
                background-color: #3a8ee6;
            }
            QTableWidget {
                border: 1px solid #dcdfe6;
                gridline-color: #eef1f6;
                background-color: #ffffff;
                font-size: 13px;
            }
            QHeaderView::section {
                background-color: #f2f6fc;
                color: #303133;
                font-weight: bold;
                border: none;
                border-bottom: 2px solid #dcdfe6;
                padding: 6px;
            }
            QTextEdit {
                border: 1px solid #dcdfe6;
                border-radius: 4px;
                background-color: #1e1e1e;
                color: #00ff66;
                font-family: "Consolas", "Courier New", monospace;
                font-size: 12px;
            }
        """)

    # 主控件与布局
    central_widget = QWidget()
    self.setCentralWidget(central_widget)
    main_layout = QHBoxLayout(central_widget)
    main_layout.setContentsMargins(15, 15, 15, 15)

    # 左右分割器（支持拖拽调节宽度）
    splitter = QSplitter(Qt.Orientation.Horizontal)

    # ------------------ 左侧：控件区 (Control Panel) ------------------
    left_widget = QWidget()
    left_layout = QVBoxLayout(left_widget)
    left_layout.setContentsMargins(5, 5, 10, 5)
    left_layout.setSpacing(15)

    # 标题
    panel_title = QLabel("⚙️ 互换控制面板")
    panel_title.setStyleSheet(
        "font-size: 18px; font-weight: bold; color: #1f2d3d; margin-bottom:"
        " 5px;"
    )
    left_layout.addWidget(panel_title)

    # 1. 输入文件配置
    input_group = QGroupBox("1. 输入 TXT 文件")
    input_layout = QVBoxLayout()
    input_layout.setSpacing(8)

    self.input_path_edit = QLineEdit()
    self.input_path_edit.setPlaceholderText("请选择要处理的 .txt 文件...")
    btn_browse_input = QPushButton("📁 浏览导入文件...")
    btn_browse_input.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_browse_input.clicked.connect(self.browse_input_file)

    input_layout.addWidget(self.input_path_edit)
    input_layout.addWidget(btn_browse_input)
    input_group.setLayout(input_layout)
    left_layout.addWidget(input_group)

    # 2. 导出设置
    output_group = QGroupBox("2. 导出文件设置")
    output_layout = QVBoxLayout()
    output_layout.setSpacing(8)

    self.output_dir_edit = QLineEdit()
    self.output_dir_edit.setPlaceholderText("请选择导出文件夹路径...")
    btn_browse_output = QPushButton("📂 选择导出文件夹...")
    btn_browse_output.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_browse_output.clicked.connect(self.browse_output_dir)

    self.output_filename_edit = QLineEdit("output_swapped.txt")

    self.delimiter_combo = QComboBox()
    self.delimiter_combo.addItems(
        ["Tab 制表符 (\\t)", "空格分隔 (Space)", "逗号分隔 (,)"]
    )

    output_layout.addWidget(QLabel("目标文件夹:"))
    output_layout.addWidget(self.output_dir_edit)
    output_layout.addWidget(btn_browse_output)
    output_layout.addWidget(QLabel("导出文件名:"))
    output_layout.addWidget(self.output_filename_edit)
    output_layout.addWidget(QLabel("导出的列分隔符:"))
    output_layout.addWidget(self.delimiter_combo)

    output_group.setLayout(output_layout)
    left_layout.addWidget(output_group)

    # 3. 核心操作按钮
    self.btn_process = QPushButton("🚀 开始两列互换并导出")
    self.btn_process.setCursor(Qt.CursorShape.PointingHandCursor)
    self.btn_process.setStyleSheet("""
            QPushButton {
                background-color: #67c23a;
                color: white;
                font-size: 15px;
                font-weight: bold;
                padding: 12px;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #85ce61;
            }
            QPushButton:pressed {
                background-color: #5daf34;
            }
        """)
    self.btn_process.clicked.connect(self.process_and_export)
    left_layout.addWidget(self.btn_process)

    # 4. 运行日志窗口
    left_layout.addWidget(QLabel("📋 运行日志与状态:"))
    self.log_text = QTextEdit()
    self.log_text.setReadOnly(True)
    self.log_text.setMaximumHeight(160)
    left_layout.addWidget(self.log_text)

    left_layout.addStretch()

    # ------------------ 右侧：数据预览区 (Data Preview) ------------------
    right_widget = QWidget()
    right_layout = QVBoxLayout(right_widget)
    right_layout.setContentsMargins(10, 5, 5, 5)

    right_title = QLabel("📊 数据实时预览")
    right_title.setStyleSheet(
        "font-size: 18px; font-weight: bold; color: #1f2d3d; margin-bottom:"
        " 5px;"
    )
    right_layout.addWidget(right_title)

    # Tab 预览页
    from PyQt6.QtWidgets import QTabWidget

    self.tabs = QTabWidget()
    self.tabs.setStyleSheet("""
            QTabWidget::pane { border: 1px solid #dcdfe6; background: white; border-radius: 4px; }
            QTabBar::tab { background: #e4e7ed; padding: 8px 16px; margin-right: 2px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected { background: #ffffff; font-weight: bold; color: #409eff; }
        """)

    # 原始数据表格
    self.raw_table = QTableWidget()
    self.raw_table.setColumnCount(2)
    self.raw_table.setHorizontalHeaderLabels(["原始第 1 列", "原始第 2 列"])
    self.raw_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.Stretch
    )

    # 互换后数据表格
    self.swapped_table = QTableWidget()
    self.swapped_table.setColumnCount(2)
    self.swapped_table.setHorizontalHeaderLabels(
        ["互换后第 1 列 (原第 2 列)", "互换后第 2 列 (原第 1 列)"]
    )
    self.swapped_table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.Stretch
    )

    self.tabs.addTab(self.raw_table, "原始数据 (Input)")
    self.tabs.addTab(self.swapped_table, "互换后预览 (Output)")

    right_layout.addWidget(self.tabs)

    # 将左右面板拖入 Splitter
    splitter.addWidget(left_widget)
    splitter.addWidget(right_widget)
    splitter.setSizes([380, 670])  # 默认比例

    main_layout.addWidget(splitter)

    self.data_rows = []
    self.log("系统就绪，请选择 TXT 文件...")

  def log(self, message):
    self.log_text.append(f"> {message}")

  def browse_input_file(self):
    file_path, _ = QFileDialog.getOpenFileName(
        self, "选择输入 TXT 文件", "", "Text Files (*.txt);;All Files (*)"
    )
    if file_path:
      self.input_path_edit.setText(file_path)
      if not self.output_dir_edit.text():
        self.output_dir_edit.setText(os.path.dirname(file_path))
      self.load_preview(file_path)

  def browse_output_dir(self):
    dir_path = QFileDialog.getExistingDirectory(self, "选择导出文件夹", "")
    if dir_path:
      self.output_dir_edit.setText(dir_path)

  def load_preview(self, file_path):
    try:
      self.data_rows = []
      with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
          line_str = line.strip()
          if not line_str:
            continue
          parts = line_str.split()
          if len(parts) >= 2:
            self.data_rows.append((parts[0], parts[1]))

      # 渲染预览表格
      self.raw_table.setRowCount(len(self.data_rows))
      self.swapped_table.setRowCount(len(self.data_rows))

      for row_idx, (col1, col2) in enumerate(self.data_rows):
        # 原始列
        self.raw_table.setItem(row_idx, 0, QTableWidgetItem(col1))
        self.raw_table.setItem(row_idx, 1, QTableWidgetItem(col2))
        # 互换列
        self.swapped_table.setItem(row_idx, 0, QTableWidgetItem(col2))
        self.swapped_table.setItem(row_idx, 1, QTableWidgetItem(col1))

      self.log(f"已加载文件: {os.path.basename(file_path)}")
      self.log(f"成功解析 {len(self.data_rows)} 行数据。")
    except Exception as e:
      QMessageBox.critical(self, "错误", f"读取文件失败: {str(e)}")
      self.log(f"错误: {str(e)}")

  def process_and_export(self):
    input_path = self.input_path_edit.text().strip()
    output_dir = self.output_dir_edit.text().strip()
    output_filename = self.output_filename_edit.text().strip()

    if not input_path or not os.path.exists(input_path):
      QMessageBox.warning(self, "警告", "请选择有效的输入 TXT 文件！")
      return

    if not output_dir or not os.path.isdir(output_dir):
      QMessageBox.warning(self, "警告", "请选择有效的导出目标文件夹！")
      return

    if not output_filename:
      QMessageBox.warning(self, "警告", "请输入导出文件名！")
      return

    full_output_path = os.path.join(output_dir, output_filename)

    # 分隔符映射
    delim_index = self.delimiter_combo.currentIndex()
    sep = "\t" if delim_index == 0 else (" " if delim_index == 1 else ",")

    try:
      count = 0
      with (
          open(input_path, "r", encoding="utf-8") as infile,
          open(full_output_path, "w", encoding="utf-8") as outfile,
      ):
        for line in infile:
          parts = line.strip().split()
          if len(parts) >= 2:
            outfile.write(f"{parts[1]}{sep}{parts[0]}\n")
            count += 1

      self.log(f"✅ 处理完成！共导出 {count} 行数据。")
      self.log(f"📁 文件保存至: {full_output_path}")
      QMessageBox.information(
          self,
          "成功",
          f"两列数据互换成功！\n文件已导出至:\n{full_output_path}",
      )

    except Exception as e:
      QMessageBox.critical(self, "导出失败", f"处理过程中发生错误:\n{str(e)}")
      self.log(f"❌ 导出失败: {str(e)}")


if __name__ == "__main__":
  app = QApplication(sys.argv)
  window = ColumnSwapperApp()
  window.show()
  sys.exit(app.exec())