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

import numpy as np

from core.config import ConfigError, DRTConfig
from core.inversion import invert
from core.io import read_eis
from core.math_engine import MIN_FREQ_POINTS
from core.reporting import summary_row, write_summary_workbook

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_FATAL = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drtcli", description="DRTexpress 无头反演与文件体检工具"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = sub.add_parser("inspect", help="读取 EIS 文件并打印解析判断（编码/列映射/符号）")
    inspect_cmd.add_argument("files", nargs="+", help="EIS 文件路径")

    invert_cmd = sub.add_parser("invert", help="按模板批量反演并输出 CSV + 汇总表")
    invert_cmd.add_argument("--config", required=True, help="*_Parameters.txt 模板路径")
    invert_cmd.add_argument("--input", nargs="+", required=True, help="EIS 文件或目录（可多个）")
    invert_cmd.add_argument("--output", required=True, help="输出目录")
    invert_cmd.add_argument("--prefix", default="", help="输出文件名前缀")
    invert_cmd.add_argument("--quiet", action="store_true", help="只输出错误与汇总")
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
    return EXIT_PARTIAL if failed else EXIT_OK


def _cmd_invert(args) -> int:
    try:
        config = DRTConfig.from_file(args.config)
    except ConfigError as exc:
        print(f"[FATAL] 模板不可用: {exc}", file=sys.stderr)
        return EXIT_FATAL
    except Exception as exc:
        print(f"[FATAL] 无法读取模板 {args.config}: {exc}", file=sys.stderr)
        return EXIT_FATAL

    files = _collect_inputs(args.input)
    if not files:
        print("[FATAL] 没有找到可处理的 EIS 文件（目录内需以 eis 开头）", file=sys.stderr)
        return EXIT_FATAL

    os.makedirs(args.output, exist_ok=True)
    rows, skipped = [], []

    for index, path in enumerate(files, start=1):
        name = os.path.basename(path)
        try:
            eis = read_eis(path)
        except Exception as exc:
            skipped.append((name, f"解析失败: {exc}"))
            print(f"[SKIP] {name}: 解析失败: {exc}", file=sys.stderr)
            continue
        if len(eis) < MIN_FREQ_POINTS:
            skipped.append((name, f"有效数据行不足 {MIN_FREQ_POINTS} 行（仅 {len(eis)} 行）"))
            print(f"[SKIP] {name}: 有效数据行不足 {MIN_FREQ_POINTS} 行", file=sys.stderr)
            continue

        try:
            result = invert(eis.freq, eis.z_exp, config)
        except Exception as exc:
            skipped.append((name, f"反演失败: {exc}"))
            print(f"[SKIP] {name}: 反演失败: {exc}", file=sys.stderr)
            continue

        stem = os.path.splitext(name)[0]
        out_name = f"{args.prefix}-{stem}.csv" if args.prefix else f"{stem}_DRT.csv"
        import pandas as pd  # 仅在需要落盘时导入，保持本模块的轻量

        pd.DataFrame({
            "Freq_Hz": 1.0 / (2.0 * np.pi * result.tau),
            "Tau_s": result.tau,
            "Log_Tau": np.log10(result.tau),
            "Gamma_Ohm": result.gamma,
        }).to_csv(os.path.join(args.output, out_name), index=False, float_format="%.8e")

        row = summary_row(result, name, index)
        rows.append(row)
        if not args.quiet:
            # 控制台输出刻意用 ASCII 单位：GBK 控制台无法编码 Ω / λ，
            # 降级成 '?' 既难看也影响日志解析（见 _make_streams_robust）。
            flags = row.get("Quality_Flags") or "none"
            print(f"[OK]   {name}: R_inf={result.R_inf:.4g} ohm, lambda={result.lam:.3g}, "
                  f"R2={result.diagnostics.get('r2', float('nan')):.6f}, quality={flags}")
        for note in eis.notes:
            if not args.quiet:
                print(f"       · {note}")

    summary_path = os.path.join(args.output, "Batch_DRT_Summary_Report.xlsx")
    written = write_summary_workbook(rows, skipped, summary_path)
    print(f"[DONE] 成功 {len(rows)} / 跳过 {len(skipped)}；汇总表: {written or '未生成'}")
    return EXIT_PARTIAL if skipped else EXIT_OK


def _make_streams_robust():
    """让控制台输出不会因为编码问题中断整批处理。

    实测：中文 Windows 的 GBK 控制台无法编码 `Ω` / `λ`，`print` 抛 UnicodeEncodeError
    会把整个批处理打断（连汇总表都不会写出）。这里把标准流的不可能字符降级为 '?'，
    而不是让一次打印毁掉一次运行。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


def main(argv=None) -> int:
    _make_streams_robust()
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "invert":
        return _cmd_invert(args)
    return EXIT_FATAL


if __name__ == "__main__":
    sys.exit(main())
