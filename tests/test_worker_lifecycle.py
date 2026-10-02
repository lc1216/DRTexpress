"""T1.2：工作器生命周期与完成信号。

两个必须成立的行为：
1. 批次工作器即使中途失败，也必须发出完成信号——否则"Execute Batch DRT Pipeline"
   按钮会永久禁用，只能重启程序。
2. 工作器不能遮蔽 QThread 自带的 finished 信号（实测重新声明会让 Qt 的自动发射
   对 Python 连接彻底失效）。
"""

import numpy as np
import pandas as pd

from core.workers import BaseWorker
from modules import drt_batch
from core.config import DRTConfig
from modules.drt_batch import BatchDRTWorker


def _write_eis_csv(path):
    """写一个能被引擎正常处理的最小 EIS 谱（保证 summary 非空）。"""
    f = np.logspace(5, -2, 45)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1j * w * 5e-7
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.8e")
    return path


def test_batch_worker_reports_completion_when_output_dir_is_invalid(qapp, tmp_workdir):
    """输出目录无效（路径穿过一个文件）：必须报错，且仍要发出完成信号。"""
    blocker = tmp_workdir / "occupied"
    blocker.write_text("i am a file", encoding="utf-8")

    worker = BatchDRTWorker([], str(blocker / "sub"), "", DRTConfig())
    completions, errors = [], []
    worker.work_done.connect(lambda *args: completions.append(args))
    worker.error.connect(errors.append)

    worker.run()  # 直接同步执行，便于断言（QThread.run 可当普通方法调用）

    assert errors, "失败路径必须发出 error 信号"
    assert completions, "失败后仍必须发出完成信号，否则批处理按钮永久禁用"


def test_batch_worker_reports_completion_when_summary_write_fails(qapp, tmp_workdir):
    """汇总表无法写出（现实场景：目标名被占用/文件被 Excel 打开）也必须走完成分支。"""
    csv = _write_eis_csv(tmp_workdir / "EIS-p-1.csv")
    out_dir = tmp_workdir / "out"
    out_dir.mkdir()
    # 用目录占住汇总表文件名 → ExcelWriter 无法创建该文件
    (out_dir / "Batch_DRT_Summary_Report.xlsx").mkdir()

    worker = BatchDRTWorker([str(csv)], str(out_dir), "RUN", DRTConfig())
    completions, errors = [], []
    worker.work_done.connect(lambda *args: completions.append(args))
    worker.error.connect(errors.append)

    worker.run()

    assert errors, "汇总表写入失败必须上报错误"
    assert completions, "写入失败后仍必须发出完成信号"
    assert completions[0][0] == 1, "已完成求解的谱图数应当照实上报"


def test_worker_does_not_shadow_qt_thread_finished(qapp):
    """自定义完成信号改名后，Qt 自带的 finished 必须仍能送达 Python 连接。"""

    class TinyWorker(BaseWorker):
        def run(self):
            self.work_done.emit()

    seen = []
    worker = TinyWorker()
    worker.finished.connect(lambda: seen.append("qt-finished"))  # QThread 内建信号
    worker.work_done.connect(lambda: seen.append("work-done"))

    worker.start()
    assert worker.wait(15000), "工作线程未在超时前结束"
    qapp.processEvents()  # 跨线程信号需要事件循环派发

    assert "qt-finished" in seen, "QThread 自带 finished 被遮蔽，Qt 的自动发射没有生效"
    assert "work-done" in seen, "自定义完成信号未送达"


def test_batch_button_recovers_even_if_worker_forgets_to_emit(qapp, tmp_workdir,
                                                              monkeypatch, no_blocking_dialogs):
    """兜底：工作器万一没发完成信号，按钮也必须靠线程结束事件恢复可用。"""
    _write_eis_csv(tmp_workdir / "EIS-p-1.csv")

    mod = drt_batch.ModDrtBatch()
    mod.edit_pre_dir.setText(str(tmp_workdir))
    mod.edit_drt_dir.setText(str(tmp_workdir / "out"))

    class ForgetfulWorker(drt_batch.BatchDRTWorker):
        def run(self):  # 故意不发 work_done
            self.error.emit("模拟：工作器忘记发完成信号")

    monkeypatch.setattr(drt_batch, "BatchDRTWorker", ForgetfulWorker)

    mod._handle_batch_drt()
    assert mod.worker.wait(15000), "工作线程未结束"
    qapp.processEvents()

    assert mod.btn_run_drt.isEnabled(), "工作器没发完成信号时，按钮被永久禁用"
