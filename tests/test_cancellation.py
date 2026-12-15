"""B 组第二项：任务取消/中断。

诚实边界（必须体现在行为里，而不是假装能"立刻停"）：
* 正在执行的那一次反演**无法中途打断**（0.3~5 秒的 C 层求解），因此取消是**协作式**的 ——
  已提交的作业跑完、未开始的不再提交；
* 取消后**仍要产出结果**：批量写部分汇总表，未处理的文件以"已取消"进 Skipped 页；
  峰稳健性评估返回**部分报告**并标记 `cancelled=True`。
"""

import threading

import numpy as np
import pandas as pd
import pytest

from core.config import DRTConfig
from core.parallel import InversionJob, JobOutcome, run_jobs


def _write_spectrum(path, r_ct=150.0, n=45):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / r_ct + 1j * w * 1e-4)
    np.savetxt(path, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    return str(path)


# ------------------------------------------------------------ run_jobs 取消
def test_stopped_before_starting_skips_everything():
    calls = []

    def worker(value):
        calls.append(value)
        return JobOutcome(index=value, filename=f"f{value}", result=value)

    flag = threading.Event()
    flag.set()
    results = run_jobs([1, 2, 3], worker, workers=1, should_stop=flag)

    assert calls == [], "已请求取消时不应再执行任何作业"
    assert all(outcome.cancelled for outcome in results)
    assert all("已取消" in outcome.reason for outcome in results)
    assert [outcome.index for outcome in results] == [1, 2, 3], "顺序与序号必须保留"


def test_stop_between_items_leaves_the_rest_cancelled():
    flag = threading.Event()
    calls = []

    def worker(value):
        calls.append(value)
        if value == 1:
            flag.set()          # 第一个作业完成后请求取消
        return JobOutcome(index=value, filename=f"f{value}", result=value)

    results = run_jobs([1, 2, 3], worker, workers=1, should_stop=flag)

    assert calls == [1]
    assert [outcome.ok for outcome in results] == [True, False, False]
    assert results[1].cancelled and results[2].cancelled


def test_concurrent_stop_is_bounded_by_the_worker_count():
    """并发下无法保证"只多跑一个"：上限是并发路数（其余取消）。"""
    flag = threading.Event()
    started = []

    def worker(value):
        started.append(value)
        flag.set()              # 第一个开始的作业立刻请求取消
        return JobOutcome(index=value, filename=f"f{value}", result=value)

    results = run_jobs(list(range(8)), worker, workers=3, should_stop=flag)

    assert len(started) <= 3, f"取消后仍启动了 {len(started)} 个作业"
    assert sum(outcome.ok for outcome in results) == len(started)
    assert sum(outcome.cancelled for outcome in results) == 8 - len(started)


def test_should_stop_accepts_a_plain_callable():
    state = {"stop": True}
    results = run_jobs([1, 2], lambda value: JobOutcome(index=value, filename="f", result=value),
                       workers=1, should_stop=lambda: state["stop"])
    assert all(outcome.cancelled for outcome in results)


# ----------------------------------------------------- 稳健性评估的部分报告
def _spectrum(n=45, noise=0.001, seed=3):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = (10.0 + 1j * w * 5e-7 + 1.0 / (1.0 / 80.0 + 1j * w * 1e-4)
         + 1.0 / (1.0 / 150.0 + 1j * w * 1e-5))
    rng = np.random.default_rng(seed)
    return f, Z * (1.0 + noise * rng.standard_normal(Z.shape))


def test_robustness_can_be_cancelled_and_returns_a_partial_report():
    from core.robustness import assess_peak_stability

    flag = threading.Event()
    flag.set()                              # 一上来就取消
    f, Z = _spectrum()
    report = assess_peak_stability(f, Z, DRTConfig(), lambda_factors=(1.0,),
                                   band_factors=(1.0, 1.0, 1.0), should_stop=flag)

    assert report.cancelled is True
    assert report.runs_used == 0, report.runs_used
    assert report.runs == 3, report.runs
    assert "取消" in report.summary()


def test_robustness_completes_normally_without_a_stop_flag():
    from core.robustness import assess_peak_stability

    f, Z = _spectrum()
    report = assess_peak_stability(f, Z, DRTConfig(), lambda_factors=(1.0,), band_factors=(1.0,))
    assert report.cancelled is False
    assert report.runs_used == 1


# --------------------------------------------------------------- GUI 接线
def test_batch_worker_cancel_writes_a_partial_summary(qapp, tmp_workdir):
    from modules.drt_batch import BatchDRTWorker

    files = [_write_spectrum(tmp_workdir / f"EIS-p-{i}.csv", r_ct=120.0 + 20 * i) for i in (1, 2, 3)]
    out_dir = tmp_workdir / "out"
    worker = BatchDRTWorker(files, str(out_dir), "", DRTConfig(), workers=1)
    payloads = []
    worker.work_done.connect(lambda count, path, skipped: payloads.append((count, path, skipped)))

    # 注意补丁目标：批处理线程已拆到 modules.batch_worker，它在模块顶部绑定了 invert_file，
    # 改 core.parallel.invert_file 影响不到它 —— 必须打 modules.batch_worker.invert_file。
    import modules.batch_worker as batch_worker_module

    original_invert = batch_worker_module.invert_file

    def cancel_after_first(job):
        worker.cancel()                     # 第一个作业结束后立刻请求取消
        return original_invert(job)

    batch_worker_module.invert_file = cancel_after_first
    try:
        worker.run()
    finally:
        batch_worker_module.invert_file = original_invert

    assert payloads, "取消后仍必须发出完成信号"
    count, summary_path, skipped = payloads[0]
    assert count == 1, f"应当只完成 1 个: {count}"
    assert summary_path and (tmp_workdir / "out" / "Batch_DRT_Summary_Report.xlsx").exists()
    summary = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx")
    assert len(summary) == 1, "部分汇总表只应包含已完成的谱"
    sheets = pd.read_excel(out_dir / "Batch_DRT_Summary_Report.xlsx", sheet_name=None)
    assert "Skipped" in sheets
    reasons = " ".join(sheets["Skipped"]["Reason"].tolist())
    assert "取消" in reasons, sheets["Skipped"].to_dict()


def test_robustness_worker_cancel_emits_a_partial_report(qapp):
    from core.models import DRTDataState
    from core.workers import RobustnessWorker

    f, Z = _spectrum()
    state = DRTDataState()
    state.freq = f
    state.Z_exp = Z
    payloads, errors = [], []
    worker = RobustnessWorker(state, DRTConfig())
    worker.result_ready.connect(payloads.append)
    worker.error.connect(errors.append)

    worker.cancel()
    worker.run()

    assert payloads and payloads[0].cancelled is True, payloads
    assert not errors, errors


def test_batch_panel_has_a_cancel_button(qapp):
    from modules.drt_batch import ModDrtBatch

    module = ModDrtBatch()
    assert hasattr(module, "btn_cancel_drt")
    assert not module.btn_cancel_drt.isEnabled(), "空闲时不该可点"


# --------------------------------------------------------------- 命令行中断
def test_cli_installs_a_sigint_handler(monkeypatch, tmp_workdir, capsys):
    """Ctrl+C 要走"收尾 + 写部分汇总表"的路径，而不是直接崩掉。"""
    import signal

    import drtcli

    installed = {}
    monkeypatch.setattr(signal, "signal", lambda number, handler: installed.setdefault(number, handler))

    path = _write_spectrum(tmp_workdir / "EIS-p-1.csv")
    template = tmp_workdir / "Template.txt"
    DRTConfig().to_file(template)

    code = drtcli.main(["invert", "--config", str(template), "--input", path,
                        "--output", str(tmp_workdir / "out"), "--quiet"])

    assert code == drtcli.EXIT_OK
    assert signal.SIGINT in installed, "未安装 SIGINT 处理器"

    handler = installed[signal.SIGINT]
    handler(signal.SIGINT, None)
    assert "中断" in capsys.readouterr().err
