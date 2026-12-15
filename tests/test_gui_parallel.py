"""B 组：GUI 端批处理并发（core.parallel 为 GUI 与 CLI 共用）。

要求（本片的核心契约）：**并发只是性能开关** —— 同一输入下 `workers=1` 与 `workers>1`
必须给出逐值一致的结果；单个坏文件不能拖垮整批；进程池不可用时如实退回线程池。
"""

import os
import time

import numpy as np
import pandas as pd
import pytest

from core.config import DRTConfig
from core.parallel import InversionJob, JobOutcome, effective_workers, invert_file, run_jobs


def _write_spectrum(path, r_ct=150.0, n=45):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / r_ct + 1j * w * 1e-4)
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    return path


# 进程池要求 worker 可 pickle：必须定义在模块顶层（早先写成测试内局部函数，
# 在进程池可用的机器上这两个用例直接以 "Can't pickle local object" 失败）
def _slow_double(value):
    if value % 2:
        time.sleep(0.01)          # 人为让完成顺序与输入顺序不同
    return value * 2


def _identity(value):
    return value


def _times10(value):
    return value * 10


class _Boom(Exception):
    pass


def _boom_worker(value):
    if value == 3:
        raise _Boom("bad file")
    return JobOutcome(index=value, filename=f"f{value}.csv", result=value)


# ------------------------------------------------------------ 并发数解析
def test_effective_workers_clamps_to_available_cpus():
    assert effective_workers(1, cpu_count=8) == 1
    assert effective_workers(4, cpu_count=8) == 4
    assert effective_workers(999, cpu_count=8) == 8, "不能超过 CPU 数"
    assert effective_workers(0, cpu_count=8) == 4, "0/None 表示自动（上限 4）"
    assert effective_workers(None, cpu_count=2) == 2
    assert effective_workers(-3, cpu_count=1) == 1


# ------------------------------------------------------------ run_jobs 契约
def test_run_jobs_keeps_input_order_when_concurrent():
    items = list(range(8))
    results = run_jobs(items, _slow_double, workers=4)
    assert results == [value * 2 for value in items]


def test_run_jobs_reports_progress_in_the_calling_thread():
    seen = []
    results = run_jobs([1, 2, 3], _identity, workers=2,
                       progress=lambda done, total: seen.append((done, total)))
    assert results == [1, 2, 3], "进度回调不能掩盖全部作业失败"
    assert sorted(done for done, _ in seen) == [1, 2, 3]
    assert {total for _, total in seen} == {3}


def test_one_failing_item_does_not_kill_the_batch():
    results = run_jobs([1, 2, 3, 4], _boom_worker, workers=2)
    assert [outcome.ok for outcome in results] == [True, True, False, True]
    assert "bad file" in results[2].reason or "Boom" in results[2].reason


def test_process_pool_failure_falls_back_to_threads(monkeypatch):
    """沙箱/受限环境里进程池会抛 PermissionError —— 必须退回线程池并告知。"""
    import core.parallel as parallel

    class RefusingPool:
        def __init__(self, *args, **kwargs):
            raise PermissionError("[WinError 5] 拒绝访问")

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", RefusingPool)
    warnings = []

    # worker 必须是可 pickle 的顶层函数，否则会先命中"不可 pickle -> 线程池"分支
    results = run_jobs([1, 2, 3], _times10, workers=3,
                       warn=warnings.append)

    assert results == [10, 20, 30]
    assert warnings and "退回线程池" in warnings[0], warnings


def test_sequential_path_does_not_start_a_pool(monkeypatch):
    import core.parallel as parallel

    def exploding(*args, **kwargs):        # 串行时不应触碰任何池
        raise AssertionError("workers=1 不该创建并发池")

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", exploding)
    monkeypatch.setattr(parallel, "ThreadPoolExecutor", exploding)
    assert run_jobs([1, 2], lambda value: value, workers=1) == [1, 2]


def test_unpicklable_worker_falls_back_to_threads_instead_of_failing_each_item():
    """局部函数/闭包不能跨进程序列化：应改走线程池，而不是把每个作业标成失败。"""
    warnings = []

    results = run_jobs([1, 2, 3], lambda value: value * 10, workers=3,
                       warn=warnings.append)

    assert results == [10, 20, 30]
    assert warnings and "不可 pickle" in warnings[0], warnings


# --------------------------------------------------------- invert_file 作业
def test_invert_file_returns_a_result_or_a_reason(tmp_workdir):
    good = _write_spectrum(tmp_workdir / "EIS-p-1.csv")
    bad = tmp_workdir / "EIS-p-2.csv"
    bad.write_text("这不是谱\n", encoding="utf-8")
    short = _write_spectrum(tmp_workdir / "EIS-p-3.csv", n=8)

    config = DRTConfig()
    outcomes = [invert_file(InversionJob(index=i, path=path, config=config))
                for i, path in enumerate([good, bad, short], start=1)]

    assert outcomes[0].ok and outcomes[0].result is not None
    assert "解析失败" in outcomes[1].reason
    assert not outcomes[2].ok and "不足" in outcomes[2].reason
    assert [outcome.index for outcome in outcomes] == [1, 2, 3]


# ------------------------------------------------------------ GUI 端接线
@pytest.mark.slow
def test_gui_worker_concurrency_matches_serial_output(qapp, tmp_workdir):
    """核心契约：GUI 批量在 workers>1 下必须与串行逐值一致。"""
    from modules.drt_batch import BatchDRTWorker

    files = [str(_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv", r_ct=120.0 + 40 * i))
             for i in (1, 2, 3)]
    config = DRTConfig(peak_deconv_enabled=True, peak_tau_positions=(1e-3, 1e-2))

    serial_dir = tmp_workdir / "serial"
    parallel_dir = tmp_workdir / "parallel"
    serial = BatchDRTWorker(files, str(serial_dir), "", config, workers=1)
    serial.run()
    concurrent = BatchDRTWorker(files, str(parallel_dir), "", config, workers=3)
    concurrent.run()

    left = pd.read_excel(serial_dir / "Batch_DRT_Summary_Report.xlsx")
    right = pd.read_excel(parallel_dir / "Batch_DRT_Summary_Report.xlsx")
    assert list(left["Filename"]) == list(right["Filename"])
    for column in left.columns:
        for one, other in zip(left[column], right[column]):
            if isinstance(one, float):
                assert (np.isnan(one) and np.isnan(other)) or one == other, column
            else:
                assert one == other, column

    assert len(serial.results) == len(concurrent.results) == 3
    for one, other in zip(serial.results, concurrent.results):
        assert np.array_equal(one.gamma, other.gamma)
        assert one.R_inf == other.R_inf


def test_gui_worker_reports_skipped_files_with_reasons(qapp, tmp_workdir):
    from modules.drt_batch import BatchDRTWorker

    good = str(_write_spectrum(tmp_workdir / "EIS-p-1.csv"))
    bad = tmp_workdir / "EIS-p-2.csv"
    bad.write_text("garbage\n", encoding="utf-8")

    outcomes = []
    worker = BatchDRTWorker([good, str(bad)], str(tmp_workdir / "out"), "", DRTConfig(), workers=2)
    worker.work_done.connect(lambda count, path, skipped: outcomes.append((count, skipped)))
    worker.run()

    assert outcomes, "完成信号未发出"
    count, skipped = outcomes[0]
    assert count == 1
    assert [name for name, _, *_ in skipped] == ["EIS-p-2.csv"]
    assert skipped[0][1], "跳过原因不能为空"


def test_batch_panel_has_a_jobs_control(qapp):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    assert hasattr(module, "spin_jobs")
    assert module.spin_jobs.value() == 1, "默认必须与既有行为一致（串行）"
    assert module.spin_jobs.minimum() == 1
    assert module.spin_jobs.maximum() >= 2
    assert "并发" in module.spin_jobs.toolTip()
