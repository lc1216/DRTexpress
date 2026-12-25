# modules/batch_worker.py
"""批量反演的后台工作器与输入/输出文件发现。

从 `modules/drt_batch` 拆出（那份文件同时承担 UI、渲染、颜色条几何与批处理线程）：
本模块只负责"跑批"——后台 QThread、进度信号、汇总表/会话/清单落盘，以及
输入/输出 CSV 的发现与自然排序。`drt_batch` 仍 re-export 这些名字，旧调用方无需改动。
"""

import os
import re
import threading

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from core.parallel import InversionJob, invert_file, run_jobs
from core.project import write_manifest
from core.reporting import (output_stems, summary_row, write_curve_csv,
                            write_session_files, write_summary_workbook)
from core.resume import is_done, load_progress, merge_rows, merge_skipped


def parse_sort_key(filename: str):
    """
    自然时序排序键解析：
    支持 EIS-p-1.csv, EIS-p-1_DRT.csv, EIS_n_30.txt 等
    返回元组: (类别权重, 充放电方向[0=p/充, 1=n/放, 2=其他], 序号, 原始名称)
    """
    fname = os.path.basename(filename).strip()
    match = re.search(r'eis[\-_]?([pn])?[\-_]?(\d+)', fname, re.IGNORECASE)
    if match:
        direction = match.group(1)
        num = int(match.group(2))
        dir_order = 0 if (direction and direction.lower() == 'p') else (1 if (direction and direction.lower() == 'n') else 2)
        return (0, dir_order, num, fname)
    
    num_match = re.search(r'(\d+)', fname)
    if num_match:
        return (1, 2, int(num_match.group(1)), fname)
        
    return (2, 2, 999999, fname)

def get_valid_input_eis_files(dir_path: str, prefix: str = "") -> list:
    """提取预处理目录中的有效 EIS 输入谱图文件。

    `prefix`：预处理时若填了前缀，产物名是 `前缀-EIS-p-1.csv`，
    不带前缀扫描规则就再也找不到它们（界面"前缀"功能因此等于不可用）。
    """
    if not os.path.exists(dir_path):
        return []
    head = (prefix.strip().lower() + "-") if prefix.strip() else ""
    valid = []
    for f in os.listdir(dir_path):
        f_lower = f.lower()
        if not f_lower.endswith(('.csv', '.txt')):
            continue
        if f_lower.endswith(('_parameters.txt', '_drt.csv', '_summary_report.xlsx')):
            continue
        if f_lower.startswith('gcd'):
            continue
        stem = f_lower[len(head):] if head and f_lower.startswith(head) else f_lower
        if stem.startswith('eis'):
            valid.append(os.path.join(dir_path, f))
    valid.sort(key=parse_sort_key)
    return valid

def get_valid_output_drt_files(dir_path: str) -> list:
    """提取 DRT 结果目录中的输出数据文件"""
    if not os.path.exists(dir_path):
        return []
    valid = []
    for f in os.listdir(dir_path):
        f_lower = f.lower()
        if not f_lower.endswith('.csv'):
            continue
        if f_lower.startswith(('batch_drt_summary', 'insitu')):
            continue
        if f_lower.startswith('eis') or f_lower.endswith('_drt.csv'):
            valid.append(os.path.join(dir_path, f))
    valid.sort(key=parse_sort_key)
    return valid


def build_common_grid(all_data: list, x_col: str, max_points: int = 2000):
    """把多条 (x, y) 曲线重采样到同一条公共横坐标网格上。

    每个谱的 tau 网格由自身频段决定，因此批量结果的点数与位置都不一致：
    直接逐行写入同一个二维数组会因长度不同而抛 ValueError，长度恰好相同时也
    会因网格不重合而横向错位。这里统一在 log10 空间（Tau_s / Freq_Hz 轴）
    或线性空间取并集网格，再逐条插值。

    返回 (x_mesh, grid_axis, z_matrix)；无有效曲线时返回 (None, None, None)。
    """
    log_axis = x_col in ("Tau_s", "Freq_Hz")
    prepared = []
    for xv, yv in all_data:
        xv = np.asarray(xv, dtype=float)
        yv = np.asarray(yv, dtype=float)
        if xv.size == 0 or yv.size == 0:
            continue
        axis = np.log10(xv) if log_axis else xv
        order = np.argsort(axis)
        axis, yv = axis[order], yv[order]
        keep = np.isfinite(axis) & np.isfinite(yv)
        axis, yv = axis[keep], yv[keep]
        if log_axis:
            keep = np.isfinite(axis)  # log10 对非正数会产生 nan/-inf
            axis, yv = axis[keep], yv[keep]
        uniq, first_idx = np.unique(axis, return_index=True)
        if uniq.size < 2:
            continue
        prepared.append((uniq, yv[first_idx]))

    if not prepared:
        return None, None, None

    grid = np.unique(np.concatenate([axis for axis, _ in prepared]))
    if grid.size > max_points:
        grid = np.linspace(grid[0], grid[-1], max_points)

    z_matrix = np.empty((len(prepared), grid.size), dtype=float)
    for row, (axis, yv) in enumerate(prepared):
        values = np.interp(grid, axis, yv)
        # 该谱自身 tau 范围之外没有测量数据：必须留空，绝不能用边缘值外推成假平台。
        outside = (grid < axis[0]) | (grid > axis[-1])
        values[outside] = np.nan
        z_matrix[row] = values

    x_mesh = 10.0 ** grid if log_axis else grid
    return x_mesh, grid, z_matrix


class BatchDRTWorker(QThread):
    """
    异步批处理工作流：集成物理扩散核提取与多峰误差上下界持久化。
    """
    progress = pyqtSignal(int, int, str)
    # 不要用 finished 这个名字：它会遮蔽 QThread.finished（实测使其自动发射失效）。
    # 载荷: (成功谱图数, 汇总表路径, [(文件名, 跳过原因), ...])
    work_done = pyqtSignal(int, str, list)
    error = pyqtSignal(str)

    def __init__(self, files, out_dir, prefix, config, workers: int = 1, resume: bool = False,
                 view_settings=None):
        super().__init__()
        self.files = files
        self.out_dir = out_dir
        self.prefix = prefix
        self.config = config
        self.workers = int(workers)   # 1 = 串行（保持既有行为）；>1 = 并发（见 core.parallel）
        self.results = []   # 每条谱的 DRTResult（内存态，供校验与下游复用）
        self.resume = bool(resume)    # True = 跳过已有汇总表里已完成的谱，只补做剩下的
        # 绘图/视图设置快照：写进项目清单方便复现（不影响反演数值）
        self.view_settings = dict(view_settings or {})
        self._cancel_event = threading.Event()

    def cancel(self):
        """请求取消批处理。

        协作式：**已提交的作业会跑完**（正在计算的那次反演无法中途打断），
        未开始的不再提交，并以"已取消（未处理）"记入跳过清单；已完成的谱照常产出汇总表。
        """
        self._cancel_event.set()

    def run(self):
        success_count = 0
        summary_path = ""
        skipped = []  # [(文件名, 跳过原因)]，供 UI 与汇总大表追溯
        try:
            if not os.path.exists(self.out_dir):
                os.makedirs(self.out_dir)

            total = len(self.files)
            summary_records = []
            written_curves = []
            resumed_rows, resumed_skipped = [], []
            stems = output_stems(self.files)

            if self.resume:
                def _csv_path(filename):
                    stem = os.path.splitext(filename)[0]
                    name = (f"{self.prefix}-{stem}.csv" if self.prefix else f"{stem}_DRT.csv")
                    return os.path.join(self.out_dir, name)

                state = load_progress(self.out_dir, self.config, csv_resolver=_csv_path)
                if state.usable:
                    resumed_rows = list(state.done_files.values())
                    resumed_skipped = list(state.skipped)
                    done_names = set(state.done_files)
                    pending = [(position, path) for position, path in enumerate(self.files, start=1)
                               if not is_done(done_names, path)]
                    skipped.extend(resumed_skipped)
                    self.error.emit(
                        f"⏩ 断点续跑：{state.reason}；本次处理 {len(pending)} 个"
                    )
                    if not pending:
                        self.error.emit("⏩ 没有需要补做的谱，直接重建汇总表")
                else:
                    self.error.emit(f"⏩ 无法续跑（{state.reason}），按整批处理")
                    pending = list(enumerate(self.files, start=1))
            else:
                pending = list(enumerate(self.files, start=1))

            jobs = [InversionJob(index=position, path=path, config=self.config)
                    for position, path in pending]
            if self.workers > 1:
                self.error.emit(f"🚀 并发批处理：{self.workers} 路（进程池优先，受限环境自动退回线程池）")

            def _report_progress(done, count):
                position = min(max(done, 1), count) - 1
                path = pending[position][1] if position < len(pending) else None
                self.progress.emit(done, count, os.path.basename(path) if path else "")

            outcomes = run_jobs(
                jobs, invert_file, workers=self.workers,
                progress=_report_progress, warn=self.error.emit,
                should_stop=self._cancel_event,
            )
            cancelled_count = sum(1 for outcome in outcomes if getattr(outcome, "cancelled", False))
            if cancelled_count:
                self.error.emit(
                    f"⏹ 已取消：本批共 {len(outcomes)} 个文件，"
                    f"未处理 {cancelled_count} 个（已完成的谱仍会写入汇总表）"
                )

            for outcome in outcomes:
                filename = outcome.filename
                source_path = str(getattr(outcome, "path", "") or filename)
                for note in outcome.notes:
                    self.error.emit(f"ℹ️ {filename}: {note}")
                if not outcome.ok:
                    skipped.append((filename, outcome.reason, source_path))
                    self.error.emit(f"文件 {filename} 跳过: {outcome.reason}")
                    continue

                try:
                    # 与单谱模块完全相同的唯一引擎（此处只做落盘与汇总）
                    result = outcome.result

                    name_no_ext = os.path.splitext(filename)[0]
                    stem = stems.get(os.path.abspath(source_path), name_no_ext)
                    save_name = f"{self.prefix}-{stem}.csv" if self.prefix else f"{stem}_DRT.csv"
                    save_path = os.path.join(self.out_dir, save_name)

                    write_curve_csv(result, save_path, self.config.area_cm2)
                    written_curves.append(save_path)

                    # 汇总行由 core.reporting 统一构造：GUI 与命令行输出逐列一致
                    summary_records.append(summary_row(result, filename, outcome.index,
                                               area_cm2=self.config.area_cm2,
                                               source_path=os.path.abspath(source_path),
                                               curve_file=save_name))
                    if summary_records[-1].get("Quality_Flags"):
                        self.error.emit(
                            f"⚠️ {filename} 质量提示: {summary_records[-1]['Quality_Flags']}"
                        )
                    self.results.append(result)
                    success_count += 1

                except Exception as file_error:
                    skipped.append((filename, f"处理失败: {file_error}", source_path))
                    self.error.emit(f"文件 {filename} 处理失败: {str(file_error)}")
                    continue

            summary_path = os.path.join(self.out_dir, "Batch_DRT_Summary_Report.xlsx")
            completed_names = [row.get("Source_Path") or row.get("Filename", "")
                               for row in summary_records]
            summary_records = merge_rows(resumed_rows, summary_records)
            skipped = merge_skipped(resumed_skipped, skipped, completed=completed_names)
            # 续跑时把上次已写出的曲线也纳入清单（按汇总表的 Filename 反推文件名）
            for row in resumed_rows:
                curve_raw = row.get("Curve_File", "")
                curve_file = curve_raw.strip() if isinstance(curve_raw, str) else ""
                if curve_file and os.path.isfile(os.path.join(self.out_dir, curve_file)):
                    written_curves.append(os.path.join(self.out_dir, curve_file))
                    continue
                stem = os.path.splitext(str(row.get("Filename", "")))[0]
                if not stem:
                    continue
                candidate = os.path.join(
                    self.out_dir,
                    f"{self.prefix}-{stem}.csv" if self.prefix else f"{stem}_DRT.csv")
                if os.path.isfile(candidate):
                    written_curves.append(candidate)
            written_curves = sorted(set(written_curves))
            written = write_summary_workbook(summary_records, skipped, summary_path)
            if not written:
                summary_path = ""
            # 会话记录：时间 / git 提交 / 环境 / 本次生效的配置（可被程序读回）
            write_session_files(
                self.out_dir, self.config,
                outputs=[summary_path] if summary_path else [],
            )
            # 项目清单：让这个目录可验证、可重跑、可对比
            write_manifest(
                self.out_dir, self.config, self.files, summary_path=summary_path,
                ok_count=len(summary_records), skipped=skipped,
                curve_paths=written_curves, view_settings=self.view_settings,
            )

        except Exception as e:
            self.error.emit(f"流水线终止错误: {str(e)}")
        finally:
            # 唯一完成出口：无论成功、失败还是中途 return，都必须发一次。
            # 否则调用方永远收不到通知，批处理按钮就再也回不来了。
            self.work_done.emit(success_count, summary_path, skipped)
