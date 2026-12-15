# core/parallel.py
"""批处理作业的并发执行（GUI 批量模块与 drtcli 共用这一份实现）。

调用方必须知道的事实：

* `run_jobs(items, worker, workers, ...)` **保持输入顺序**返回结果列表；
  并发只影响速度，不影响结果 —— 同一输入下 `workers=1` 与 `workers>1` 必须逐值一致（有测试钉住）。
* 并发优先用**进程池**；若环境不允许（例如沙箱禁止命名管道，`ProcessPoolExecutor` 会抛
  `PermissionError [WinError 5]`）则自动退回**线程池**并如实告知；再不行退回串行。
  实测：并发下的重活是 numpy/BLAS 与 QP 求解，线程退回路线仍能拿到约 2.4×（6 谱，jobs=4）。
* `invert_file()` 是**顶层函数**，因为进程池要求可 pickle；它自己捕获异常，
  因此单个坏文件只会变成一条 `JobOutcome(reason=...)`，不会让整批崩掉。
* `JobOutcome.result` 是 `core.inversion.DRTResult`（纯数值容器），可跨进程传回。
"""

from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from core.config import DRTConfig
from core.inversion import invert
from core.io import read_eis
from core.math_engine import MIN_FREQ_POINTS

_AUTO_WORKER_CAP = 4


@dataclass
class InversionJob:
    """一个待反演的文件（配置随作业一起传，便于跨进程）。"""

    index: int
    path: str
    config: DRTConfig
    label: str = ""

    @property
    def display_name(self) -> str:
        return self.label or os.path.basename(str(self.path))


@dataclass
class JobOutcome:
    """单个作业的结果或跳过原因（二选一）。"""

    index: int
    filename: str
    result: object = None
    reason: str = ""
    notes: list = field(default_factory=list)
    cancelled: bool = False
    # 输入文件的全路径（供续跑/汇总表按路径去重；同名不同目录的谱不能互相覆盖）
    path: str = ""

    @property
    def ok(self) -> bool:
        return self.result is not None


def effective_workers(requested, cpu_count: int = None) -> int:
    """把请求的并发数钳到 `[1, CPU 数]`；`None`/`0` 表示自动（`min(4, CPU)`）。"""
    total = int(os.cpu_count() or 1) if cpu_count is None else max(int(cpu_count), 1)
    if requested is None or int(requested) <= 0:
        return max(1, min(_AUTO_WORKER_CAP, total))
    return max(1, min(int(requested), total))


def invert_file(job: InversionJob) -> JobOutcome:
    """读取 + 校验 + 反演一个文件（顶层函数，进程池需要可 pickle）。"""
    filename = job.display_name
    source_path = str(getattr(job, "path", "") or "")
    try:
        eis = read_eis(job.path)
    except Exception as exc:
        return JobOutcome(job.index, filename, None, f"解析失败: {exc}", path=source_path)
    if len(eis) < MIN_FREQ_POINTS:
        return JobOutcome(
            job.index, filename, None,
            f"有效数据行不足 {MIN_FREQ_POINTS} 行（仅 {len(eis)} 行）",
            path=source_path,
        )
    try:
        result = invert(eis.freq, eis.z_exp, job.config)
    except Exception as exc:
        return JobOutcome(job.index, filename, None, f"反演失败: {exc}", path=source_path)
    return JobOutcome(job.index, filename, result, "", list(eis.notes), path=source_path)


def cancelled_outcome(item, position) -> JobOutcome:
    """为"未执行/被取消"的作业构造一条如实记录（顺序与序号保持不变）。"""
    return JobOutcome(
        index=int(getattr(item, "index", position)),
        filename=getattr(item, "display_name", None) or str(item),
        result=None, reason="已取消（未处理）", cancelled=True,
        path=str(getattr(item, "path", "") or ""),
    )


def _is_stopped(should_stop) -> bool:
    """`should_stop` 既接受 `threading.Event` 也接受普通可调用对象。"""
    if should_stop is None:
        return False
    if hasattr(should_stop, "is_set"):
        return bool(should_stop.is_set())
    if callable(should_stop):
        return bool(should_stop())
    return bool(should_stop)


def run_jobs(items, worker, workers=1, progress=None, warn=None, should_stop=None) -> list:
    """并发执行作业，**按输入顺序**返回结果列表。

    `progress(done, total)` 在调用方线程里被回调（GUI 可直接在这里发信号）；
    `warn(message)` 用于报告"进程池不可用、已退回线程池"这类环境信息；
    `should_stop`（`threading.Event` 或回调）请求**协作式取消**：

    * 已经提交的作业会跑完 —— 正在计算的那次反演（0.3~5 秒，C 层求解）**无法中途打断**；
    * 尚未开始的作业不再提交，返回 `JobOutcome(cancelled=True, reason="已取消（未处理）")`；
    * 因此取消的"多跑量"上限是并发路数，而不是 1。
    """
    items = list(items)
    if not items:
        return []

    count = effective_workers(workers)
    if count <= 1 or len(items) <= 1:
        results = []
        for position, item in enumerate(items, start=1):
            if _is_stopped(should_stop):
                results.append(cancelled_outcome(item, position))
                continue
            results.append(worker(item))
            if progress:
                progress(position, len(items))
        return results

    if _is_stopped(should_stop):
        return [cancelled_outcome(item, position) for position, item in enumerate(items, start=1)]

    def _collect(executor):
        futures, outcomes = {}, [None] * len(items)
        done = 0
        for position, item in enumerate(items):
            if _is_stopped(should_stop):
                outcomes[position] = cancelled_outcome(item, position)
                done += 1
                if progress:
                    progress(done, len(items))
                continue
            futures[executor.submit(worker, item)] = position
        for future in as_completed(futures):
            position = futures[future]
            try:
                outcomes[position] = future.result()
            except Exception as exc:          # worker 自己会捕获业务异常；这里兜住并发层异常
                item = items[position]
                name = getattr(item, "display_name", str(item))
                outcomes[position] = JobOutcome(
                    getattr(item, "index", position), name, None,
                    f"并发执行失败: {type(exc).__name__}: {exc}",
                    path=str(getattr(item, "path", "") or ""),
                )
            done += 1
            if progress:
                progress(done, len(items))
        return outcomes

    # 先判断 worker 是否可 pickle：局部函数/闭包不能跨进程序列化，
    # 提交后只会让**每个**作业都以 "Can't pickle local object" 失败（测试里踩过）。
    # 这种情况直接退到线程池，并在日志里说明原因，而不是逐项静默失败。
    try:
        pickle.dumps(worker)
        picklable = True
    except Exception as exc:
        picklable = False
        if warn:
            warn(f"⚠️ worker 不可 pickle（{type(exc).__name__}: {exc}），改用线程池并发")

    if picklable:
        try:
            with ProcessPoolExecutor(max_workers=count) as pool:
                return _collect(pool)
        except Exception as exc:
            if warn:
                warn(f"⚠️ 进程池不可用（{type(exc).__name__}: {exc}），已退回线程池并发")

    try:
        with ThreadPoolExecutor(max_workers=count) as pool:
            return _collect(pool)
    except Exception as exc:
        if warn:
            warn(f"⚠️ 线程池也不可用（{type(exc).__name__}: {exc}），改为串行执行")
        # 末级串行兜底同样要保留取消语义与警告通道
        return run_jobs(items, worker, workers=1, progress=progress,
                        warn=warn, should_stop=should_stop)
