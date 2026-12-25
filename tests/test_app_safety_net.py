"""T1.1b：槽函数异常安全网。

PyQt6 里槽函数抛出未捕获异常会走 qFatal() → abort()，整个程序消失（实测退出码
-1073740791 / 0xC0000409）。这类失败必须降级为"一条错误日志"，因此本测试在
独立子进程里验证"进程仍存活且异常被记录"——用子进程而不是进程内，是因为
修复前它会直接杀掉整个测试进程。
"""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"

CHILD_SCRIPT = '''
import os, sys
sys.path.insert(0, {src_root!r})
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
import main as m


class Boom(QObject):
    sig = pyqtSignal()

    def boom(self):
        raise RuntimeError("boom from slot")


app = m.SafeApplication([])
window = m.WorkstationPlatform()
app.error_reporter = window.log_msg          # 与 main.py 的 __main__ 接线一致

b = Boom()
b.sig.connect(b.boom)
QTimer.singleShot(0, b.sig.emit)      # 触发爆炸
QTimer.singleShot(300, app.quit)      # 只要还活着，就能正常退出
rc = app.exec()
reported = "已拦截" in window.txt_log.toPlainText()   # 异常是否进了平台日志
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    fh.write("survived rc=%s caught=%d reported=%s" % (rc, len(app.caught_exceptions), reported))
'''


def test_exception_in_slot_does_not_kill_the_process(qapp, tmp_workdir):
    """槽里抛异常后：进程必须正常退出（而非 abort），且异常被记录。"""
    child = tmp_workdir / "child_slot_boom.py"
    child.write_text(CHILD_SCRIPT.format(src_root=str(SRC_ROOT)), encoding="utf-8")
    result_file = tmp_workdir / "child_result.txt"
    log_file = tmp_workdir / "child_log.txt"

    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    with open(log_file, "w", encoding="utf-8") as log:
        completed = subprocess.run(
            [sys.executable, str(child), str(result_file)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
        )

    log_text = log_file.read_text(encoding="utf-8", errors="replace")
    assert completed.returncode == 0, (
        f"子进程被终止（returncode={completed.returncode}），槽异常仍未兜住。日志:\n{log_text[-2000:]}"
    )
    assert result_file.exists(), f"子进程未写出结果文件。日志:\n{log_text[-2000:]}"
    result = result_file.read_text(encoding="utf-8")
    assert result.startswith("survived"), "子进程未正常走完事件循环"
    assert "reported=True" in result, f"被拦截的异常没有写进平台日志: {result}"
    assert "boom from slot" in log_text, "被拦截的异常应当留下可排查的痕迹（traceback）"
