"""本仓库的行覆盖率测量（stdlib 实现，不依赖 coverage/pytest-cov）。

为什么不用 pytest-cov：本机 `pip install` 被沙箱挡住（临时目录不可用），
所以用 `sys.settrace` 直接量。只统计 `src/core/`、`src/modules/`、`src/style/`、
`src/main.py`、`src/drtcli.py`。

用法：
    python tools/coverage_probe.py                # 默认跑快集（-m "not slow"）
    python tools/coverage_probe.py --all          # 跑全量（含 slow，会慢很多）
    python tools/coverage_probe.py --only core    # 只看某些前缀

注意：settrace 有开销（本工具只对目标文件开行事件），因此默认只跑快集 ——
它的作用是"看哪个模块薄"，不是门禁。
"""

from __future__ import annotations

import argparse
import ast
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET_PREFIXES = ("src/core/", "src/modules/", "src/style/")
TARGET_FILES = ("src/main.py", "src/drtcli.py")


def _target(path: str) -> bool:
    try:
        rel = Path(path).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return False
    if any(rel.startswith(prefix) for prefix in TARGET_PREFIXES):
        return True
    return rel in TARGET_FILES


def _executable_lines(path: Path) -> set[int]:
    """用 ast 找出"可执行行"（含 def/class 行），作为覆盖率分母。"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            lines.add(node.lineno)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="包含 slow 测试")
    parser.add_argument("--only", default="", help="只显示路径含该子串的模块")
    parser.add_argument("--pytest-args", default="", help="替换测试目标（默认 tests）")
    args = parser.parse_args()

    covered: dict[str, set[int]] = {}
    lock = threading.Lock()
    # 关键：_target() 会做 Path.resolve()（碰文件系统）。如果每个**行事件**都调一次，
    # 就是把一次 2 秒的测试拖成七分钟以上（实测过）。按文件名缓存判定结果。
    target_cache: dict[str, bool] = {}

    def is_target(filename: str) -> bool:
        cached = target_cache.get(filename)
        if cached is None:
            cached = _target(filename)
            target_cache[filename] = cached
        return cached

    def tracer(frame, event, arg):
        filename = frame.f_code.co_filename
        if not is_target(filename):
            return None
        if event == "line":
            lines = covered.get(filename)
            if lines is None:
                lines = covered[filename] = set()
            lines.add(frame.f_lineno)
        return tracer


    import pytest

    # --pytest-args 给的是**替换**测试目标（不是追加）：
    # 之前追加的写法会变成 "tests tests/xxx.py"，实际跑了整个套件，很容易误判。
    targets = args.pytest_args.split() if args.pytest_args else ["tests"]
    argv = ["-q", "-p", "no:cacheprovider", "-p", "no:tmpdir",
            "-c", str(ROOT / "tests" / "pytest.ini")] + targets
    argv += ["-m", ""] if args.all else ["-m", "not slow"]

    sys.settrace(tracer)
    threading.settrace(tracer)
    try:
        exit_code = pytest.main(argv)
    finally:
        sys.settrace(None)
        threading.settrace(None)

    rows = []
    for path in sorted(list((ROOT / "src" / "core").rglob("*.py"))
                       + list((ROOT / "src" / "modules").rglob("*.py"))
                       + list((ROOT / "src" / "style").rglob("*.py"))):
        rel = path.relative_to(ROOT).as_posix()
        if "__pycache__" in rel:
            continue
        if args.only and args.only not in rel:
            continue
        executable = _executable_lines(path)
        if not executable:
            continue
        hit = covered.get(str(path.resolve()), set()) & executable
        rows.append((rel, len(hit), len(executable), 100.0 * len(hit) / len(executable)))

    rows.sort(key=lambda row: row[3])
    print("\n=== 行覆盖率（只统计 src/core/、src/modules/ 与 src/style/）===")
    for rel, hit, total, pct in rows:
        bar = "#" * int(pct / 4)
        print(f"{rel:34s} {pct:5.1f}%  {hit:4d}/{total:<4d} {bar}")

    total_hit = sum(row[1] for row in rows)
    total_all = sum(row[2] for row in rows)
    if total_all:
        print(f"\n合计：{100.0 * total_hit / total_all:.1f}%  ({total_hit}/{total_all} 行)")
    print(f"pytest 退出码：{exit_code}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
