"""pytest 全局配置：无头运行 Qt（offscreen），并保证仓库根目录在 sys.path 上。

放在仓库根目录是有意的：pytest 会把 conftest.py 所在目录插入 sys.path，
这样 tests/ 下的用例可以 import core.* / modules.* / main。
"""

import os

# 必须在任何 PyQt6 导入之前设置，否则 QApplication 会尝试连接真实显示。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil
import uuid
from pathlib import Path

import pytest

_ARTIFACT_ROOT = Path(__file__).resolve().parent / "tests" / "_artifacts"


@pytest.fixture(scope="session")
def qapp():
    """全测试会话共享一个 QApplication（Qt 只允许存在一个）。"""
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def tmp_workdir():
    """工作区内的临时目录，替代 pytest 的 tmp_path。

    本机上 tempfile.mkdtemp()（pytest 的 tmpdir 机制底层用它）创建的目录
    连创建进程自己都无法写入/列出，而 os.makedirs 的默认权限正常，
    因此测试自定义这个夹具，并在同一进程内自行清理。
    """
    path = _ARTIFACT_ROOT / uuid.uuid4().hex[:8]
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def no_blocking_dialogs(monkeypatch):
    """把 QMessageBox 的模态方法替换为记录器，避免测试阻塞在弹窗上。"""
    from PyQt6.QtWidgets import QMessageBox

    calls = []

    def _record(kind):
        def _fn(*args, **kwargs):
            calls.append((kind, args[1] if len(args) > 1 else ""))

        return _fn

    for name in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(_record(name)))
    return calls
