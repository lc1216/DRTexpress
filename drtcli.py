#!/usr/bin/env python
# drtcli.py
"""DRTexpress 无头命令行入口（不依赖 Qt，可用于脚本化批处理与回归）。

用法：

    drtcli inspect  <file>...                       # 只读文件并打印解析判断
    drtcli invert   --config TEMPLATE.txt \
                    --input <file|dir>... \
                    --output DIR [--prefix P] [--quiet]

退出码：0 = 全部成功；1 = 有文件被跳过或失败；2 = 致命错误（配置非法、无有效输入）。
"""

from __future__ import annotations

import argparse
import os
import sys
import threading

from core.config import ConfigError, DRTConfig
from core.inversion import invert
from core.io import read_eis
from core.kk import lin_kk, suggest_point_drops
from core.parallel import InversionJob, JobOutcome, invert_file, run_jobs
from core.presets import PresetStore
from core.project import compare_projects, plan_rerun, verify_project, write_manifest
from core.resume import is_done, load_progress, merge_rows, merge_skipped
from core.robustness import assess_peak_stability
from core.reporting import (output_stems, summary_row, write_curve_csv,
                            write_session_files, write_summary_workbook)

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_FATAL = 2
EXIT_INTERRUPTED = 130   # 128 + SIGINT，符合 shell 惯例


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drtcli", description="DRTexpress 无头反演与文件体检工具"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = sub.add_parser("inspect", help="读取 EIS 文件并打印解析判断（编码/列映射/符号）")
    inspect_cmd.add_argument("files", nargs="+", help="EIS 文件路径")

    sub.add_parser("presets", help="列出自带的参数预设（含用户自定义）")

    project_cmd = sub.add_parser("project", help="项目目录的验证 / 重跑 / 对比")
    project_sub = project_cmd.add_subparsers(dest="project_command", required=True)

    verify_cmd = project_sub.add_parser("verify", help="检查项目是否自洽、参数是否与记录一致")
    verify_cmd.add_argument("directory")
    verify_cmd.add_argument("--config", help="对照的模板（可选）")
    verify_cmd.add_argument("--preset", help="对照的预设名（可选）")

    rerun_cmd = project_sub.add_parser("rerun", help="用项目记录的配置与输入重跑一遍")
    rerun_cmd.add_argument("directory")
    rerun_cmd.add_argument("--output", help="输出目录（默认写到 <directory>_rerun）")
    rerun_cmd.add_argument("--jobs", type=int, default=1)
    rerun_cmd.add_argument("--quiet", action="store_true")

    compare_cmd = project_sub.add_parser("compare", help="逐谱逐列对比两个项目")
    compare_cmd.add_argument("first")
    compare_cmd.add_argument("second")
    compare_cmd.add_argument("--tolerance", type=float, default=1e-9)

    invert_cmd = sub.add_parser("invert", help="按模板或预设批量反演并输出 CSV + 汇总表")
    invert_cmd.add_argument("--config", help="*_Parameters.txt 模板路径（与 --preset 二选一）")
    invert_cmd.add_argument("--preset", help="使用某个参数预设（名字见 drtcli presets）")
    invert_cmd.add_argument("--input", nargs="+", required=True, help="EIS 文件或目录（可多个）")
    invert_cmd.add_argument("--output", required=True, help="输出目录")
    invert_cmd.add_argument("--prefix", default="", help="输出文件名前缀")
    invert_cmd.add_argument("--quiet", action="store_true", help="只输出错误与汇总")
    invert_cmd.add_argument("--resume", action="store_true",
                            help="断点续跑：跳过汇总表里已完成的谱，只补做剩下的（配置变化时自动整批重跑）")
    invert_cmd.add_argument("--robustness", action="store_true",
                            help="额外评估峰稳健性（每谱约 9 次反演，约 3~5 秒）")
    invert_cmd.add_argument("--jobs", type=int, default=1,
                            help="并发文件数（>1 时优先用进程池，环境不允许则自动退回线程池）")
    return parser


def _collect_inputs(paths) -> list:
    files = []
    for path in paths:
        if os.path.isdir(path):
            for name in sorted(os.listdir(path)):
                if name.lower().endswith((".csv", ".txt", ".dat")) and name.lower().startswith("eis"):
                    files.append(os.path.join(path, name))
        elif os.path.isfile(path):
            files.append(path)
    return files


def _cmd_inspect(args) -> int:
    failed = 0
    for path in args.files:
        try:
            eis = read_eis(path)
        except Exception as exc:
            print(f"[FAIL] {os.path.basename(path)}: {exc}")
            failed += 1
            continue
        print(f"[OK]   {os.path.basename(path)}: {len(eis)} 点, "
              f"{eis.freq.max():.4g} ~ {eis.freq.min():.4g} Hz")
        for note in eis.notes:
            print(f"       · {note}")

        # 数据体检：Lin-KK 一致性 + 残余趋势 + 去点建议（不通过时才给建议，避免噪声）
        try:
            kk = lin_kk(eis.freq, eis.z_exp)
            print(f"       · Lin-KK: {kk.verdict}")
            print(f"       · 结论: {kk.recommendation}")
            if not kk.is_compliant and not kk.trend.get("is_systematic"):
                suggestion = suggest_point_drops(eis.freq, eis.z_exp)
                if suggestion["passed"]:
                    dropped = ", ".join(f"{value:.4g}" for value in suggestion["dropped_freqs"])
                    print(f"       · 建议去掉 {suggestion['n_dropped']} 个频点可使其通过: f = {dropped} Hz")
                else:
                    print(f"       · {suggestion['reason']}")
        except Exception as exc:
            print(f"       · Lin-KK 未能执行: {exc}")
    return EXIT_PARTIAL if failed else EXIT_OK


def _curve_name(filename, prefix, stem=None) -> str:
    """输出曲线文件名：同名不同目录的输入在 output_stems 里已被加上序号。"""
    base = stem if stem else os.path.splitext(os.path.basename(filename))[0]
    return f"{prefix}-{base}.csv" if prefix else f"{base}_DRT.csv"


def _write_drt_csv(result, filename, out_dir, prefix, area_cm2=0.0, stem=None) -> str:
    path = os.path.join(out_dir, _curve_name(filename, prefix, stem=stem))
    return write_curve_csv(result, path, area_cm2)


def _process_one(job):
    """单个文件的完整处理（顶层函数，便于进程池 pickle）。

    返回 `(序号, 文件名, 汇总行或 None, 跳过原因或 None, 备注列表, 输入全路径)`。
    """
    index, path, out_dir, prefix, config, with_robustness, stem = job
    name = os.path.basename(path)
    outcome = invert_file(InversionJob(index=index, path=path, config=config))
    if not outcome.ok:
        return index, name, None, outcome.reason, [], path
    result = outcome.result
    try:
        _write_drt_csv(result, name, out_dir, prefix, config.area_cm2, stem=stem)
    except Exception as exc:
        return index, name, None, f"写出 CSV 失败: {exc}", [], path
    eis = read_eis(path)
    stability, stability_note = None, []
    if with_robustness:
        try:
            stability = assess_peak_stability(eis.freq, eis.z_exp, config)
            stability_note = [f"峰稳健性：稳健 {len(stability.robust_peaks())} / "
                              f"非稳健 {len(stability.fragile_peaks())}"]
        except Exception as exc:
            stability_note = [f"峰稳健性评估失败（已跳过）: {exc}"]

    row = summary_row(result, name, index, area_cm2=config.area_cm2, stability=stability,
                      source_path=os.path.abspath(path),
                      curve_file=_curve_name(name, prefix, stem=stem))
    return index, name, row, None, list(eis.notes) + stability_note, path


def _cmd_presets(args) -> int:
    store = PresetStore()
    presets = store.list()
    print(f"可用参数预设（{len(presets)} 个；用户预设目录: {store.path}）:")
    for preset in presets:
        origin = "内置" if preset.builtin else "用户"
        print(f"  · {preset.name}  [{origin}]")
        if preset.description:
            print(f"      {preset.description}")
    if store.last_error:
        print(f"[WARN] {store.last_error}", file=sys.stderr)
    return EXIT_OK


def _resolve_config(args):
    """返回 (config, 错误信息)。--config 与 --preset 二选一。"""
    if args.config and args.preset:
        return None, "同时给了 --config 与 --preset，请只用一个"
    if args.preset:
        try:
            return PresetStore().get(args.preset).config, ""
        except KeyError as exc:
            return None, str(exc)
    if not args.config:
        return None, "必须给出 --config 或 --preset 之一"
    try:
        return DRTConfig.from_file(args.config), ""
    except ConfigError as exc:
        return None, f"模板不可用: {exc}"
    except Exception as exc:
        return None, f"无法读取模板 {args.config}: {exc}"


def _cmd_project(args) -> int:
    if args.project_command == "verify":
        config = None
        if args.preset:
            try:
                config = PresetStore().get(args.preset).config
            except KeyError as exc:
                print(f"[FATAL] {exc}", file=sys.stderr)
                return EXIT_FATAL
        elif args.config:
            try:
                config = DRTConfig.from_file(args.config)
            except Exception as exc:
                print(f"[FATAL] 无法读取模板 {args.config}: {exc}", file=sys.stderr)
                return EXIT_FATAL
        try:
            report = verify_project(args.directory, config=config)
        except Exception as exc:
            print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr)
            return EXIT_FATAL
        for line in report.summary().splitlines():
            print(line)
        if report.manifest is not None:
            print(f"  项目生成于 {report.manifest.created_utc}"
                  f"（git {report.manifest.git_revision}），"
                  f"完成 {report.manifest.counts.get('ok', 0)} 个谱")
        return EXIT_OK if report.ok else EXIT_PARTIAL

    if args.project_command == "compare":
        try:
            report = compare_projects(args.first, args.second, tolerance=args.tolerance)
        except Exception as exc:
            print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr)
            return EXIT_FATAL
        print(report.summary())
        return EXIT_OK if report.identical else EXIT_PARTIAL

    if args.project_command == "rerun":
        try:
            plan = plan_rerun(args.directory)
        except Exception as exc:
            print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr)
            return EXIT_FATAL
        if plan.missing_inputs:
            print(f"[WARN] 有 {len(plan.missing_inputs)} 个输入文件已不存在: "
                  f"{', '.join(plan.missing_inputs[:5])}", file=sys.stderr)
        inputs = [path for path in plan.inputs if os.path.isfile(path)]
        if not inputs:
            print("[FATAL] 项目的输入文件都不存在了，无法重跑", file=sys.stderr)
            return EXIT_FATAL
        output = args.output or (os.path.abspath(args.directory).rstrip("\\/") + "_rerun")
        print(f"[RERUN] 用项目记录的参数重跑 {len(inputs)} 个谱 → {output}")
        return _invert_files(plan.config, inputs, output, prefix="", jobs=args.jobs,
                             quiet=args.quiet, resume=False, robustness=False)

    print(f"[FATAL] 未知的 project 子命令: {args.project_command}", file=sys.stderr)
    return EXIT_FATAL


def _cmd_invert(args) -> int:
    config, problem = _resolve_config(args)
    if config is None:
        print(f"[FATAL] {problem}", file=sys.stderr)
        return EXIT_FATAL

    files = _collect_inputs(args.input)
    if not files:
        print("[FATAL] 没有找到可处理的 EIS 文件（目录内需以 eis 开头）", file=sys.stderr)
        return EXIT_FATAL

    return _invert_files(config, files, args.output, prefix=args.prefix, jobs=args.jobs,
                         quiet=args.quiet, resume=bool(getattr(args, "resume", False)),
                         robustness=bool(getattr(args, "robustness", False)))


def _invert_files(config, files, output, prefix="", jobs=1, quiet=False,
                  resume=False, robustness=False) -> int:
    args = type("Args", (), {"output": output, "prefix": prefix, "quiet": quiet,
                             "jobs": jobs, "resume": resume, "robustness": robustness})()
    os.makedirs(output, exist_ok=True)
    rows, skipped = [], []
    all_inputs = list(files)          # 清单必须记录**完整**输入（含续跑跳过的），否则 rerun 失效
    stems = output_stems(all_inputs)

    resumed_rows, resumed_skipped = [], []
    if args.resume:
        def _csv_path(filename):
            stem = os.path.splitext(filename)[0]
            return os.path.join(args.output,
                                f"{args.prefix}-{stem}.csv" if args.prefix else f"{stem}_DRT.csv")

        state = load_progress(args.output, config, csv_resolver=_csv_path)
        if state.usable:
            resumed_rows = list(state.done_files.values())
            resumed_skipped = list(state.skipped)
            done = set(state.done_files)
            files = [path for path in files if not is_done(done, path)]
            print(f"[RESUME] {state.reason}；本次处理 {len(files)} 个")
        else:
            print(f"[RESUME] 无法续跑（{state.reason}），按整批处理", file=sys.stderr)
    skipped.extend(resumed_skipped)

    jobs = [(index, path, args.output, args.prefix, config, bool(args.robustness),
             stems.get(os.path.abspath(path)))
            for index, path in enumerate(files, start=1)]
    stop_flag = threading.Event()
    _install_stop_handler(stop_flag)

    results = run_jobs(
        jobs, _process_one, workers=max(1, int(args.jobs)),
        warn=lambda message: print(message, file=sys.stderr),
        should_stop=stop_flag,
    )

    # 被取消的作业可能以 JobOutcome 形式返回（run_jobs 的取消语义），统一成同一形状
    normalized = []
    for item in results:
        if isinstance(item, JobOutcome):
            normalized.append((item.index, item.filename, item.result,
                               item.reason or "已取消（未处理）", list(item.notes), item.path))
        else:
            normalized.append(tuple(item))

    for index, name, row, reason, notes, path in sorted(normalized, key=lambda item: item[0]):
        if reason is not None:
            skipped.append((name, reason, path))
            print(f"[SKIP] {name}: {reason}", file=sys.stderr)
            continue
        rows.append(row)
        if not args.quiet:
            # 控制台输出刻意用 ASCII 单位：GBK 控制台无法编码 Ω / λ，
            # 降级成 '?' 既难看也影响日志解析（见 _make_streams_robust）。
            flags = row.get("Quality_Flags") or "none"
            print(f"[OK]   {name}: R_inf={row['R_inf_Ohm']:.4g} ohm, "
                  f"lambda={row['Lambda']:.3g}, R2={row['R2']:.6f}, quality={flags}")
            for note in notes:
                print(f"       · {note}")

    summary_path = os.path.join(args.output, "Batch_DRT_Summary_Report.xlsx")
    completed_names = [row.get("Source_Path") or row.get("Filename", "") for row in rows]
    rows = merge_rows(resumed_rows, rows)
    skipped = merge_skipped(resumed_skipped, skipped, completed=completed_names)
    written = write_summary_workbook(rows, skipped, summary_path)
    write_manifest(output, config, all_inputs, summary_path=written,
                   ok_count=len(rows), skipped=skipped)
    write_session_files(args.output, config, outputs=[written] if written else [])
    if stop_flag.is_set():
        print(f"[INTERRUPTED] 已中断：成功 {len(rows)} / 未处理或跳过 {len(skipped)}；"
              f"汇总表: {written or '未生成'}")
        return EXIT_INTERRUPTED
    print(f"[DONE] 成功 {len(rows)} / 跳过 {len(skipped)}；汇总表: {written or '未生成'}")
    return EXIT_PARTIAL if skipped else EXIT_OK


def _install_stop_handler(flag):
    """Ctrl+C 时**先收尾**（已完成的谱仍写出汇总表），而不是直接抛栈退出。"""
    import signal

    def handler(signum, frame):
        flag.set()
        print("[WARN] 收到中断信号：正在收尾，已完成的谱仍会写入汇总表；再按一次可强制退出",
              file=sys.stderr)

    try:
        signal.signal(signal.SIGINT, handler)
    except (ValueError, OSError, AttributeError):
        # 非主线程 / 平台不支持时装不上信号处理器，此时靠 Ctrl+C 的默认行为
        pass


def _make_streams_robust():
    """让控制台输出不会因为编码问题中断整批处理。

    实测：中文 Windows 的 GBK 控制台无法编码 `Ω` / `λ`，`print` 抛 UnicodeEncodeError
    会把整个批处理打断（连汇总表都不会写出）。这里把标准流的不可能字符降级为 '?'，
    而不是让一次打印毁掉一次运行。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, OSError, ValueError):
            pass          # StringIO 等没有 reconfigure；退化即可


def main(argv=None) -> int:
    _make_streams_robust()
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "invert":
        return _cmd_invert(args)
    if args.command == "presets":
        return _cmd_presets(args)
    if args.command == "project":
        return _cmd_project(args)
    return EXIT_FATAL


if __name__ == "__main__":
    sys.exit(main())
