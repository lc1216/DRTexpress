"""本仓库的静态检查（stdlib 实现，不依赖 ruff）。

为什么不用 ruff：本机 `pip install ruff` 被沙箱挡住（临时目录不可用，退出码 1），
因此把**最高价值的几条检查**用 ast 自己实现，并把 ruff 的配置写进
packaging/pyproject.toml（`ruff check --config packaging/pyproject.toml .`）。
源码位于 src/，tools/ 与 packaging/ 也纳入检查。

检查项（都是真会咬人的）：
1. F401 未使用的 import；
2. 裸 `except:` / `except Exception: pass`（吞异常）；
3. 库里用 print() 输出（会污染 CLI/被缓冲吞掉，本仓库统一走 logging/回调）。

用法：python tools/lint_probe.py [--fix-imports]
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

TARGET_DIRS = ("src/core", "src/modules", "src/style", "packaging")
TARGET_FILES = ("src/main.py", "src/drtcli.py", "tools")
SKIP_PARTS = {"__pycache__", ".git", "tests"}


def iter_sources(root: Path):
    for name in TARGET_FILES:
        path = root / name
        if path.is_file():
            yield path
        elif path.is_dir():
            for child in sorted(path.rglob("*.py")):
                if not SKIP_PARTS & set(child.parts):
                    yield child
    for name in TARGET_DIRS:
        for path in sorted((root / name).rglob("*.py")):
            if not SKIP_PARTS & set(path.parts):
                yield path


def find_unused_imports(tree: ast.Module) -> list:
    """返回 [(lineno, name, full_line)]。只处理简单情况（import x / from m import y as z）。"""
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                imported[bound] = (node.lineno, alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue          # from __future__ import annotations 是编译指令，不是名字
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                imported[bound] = (node.lineno, f"{node.module or ''}.{alias.name}")

    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            cursor = node
            while isinstance(cursor, ast.Attribute):
                cursor = cursor.value
            if isinstance(cursor, ast.Name):
                used.add(cursor.id)
    # 避免误报：字符串里出现的名字（__all__、getattr("x")）也算用到
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            used.add(node.value)

    unused = []
    for bound, (lineno, target) in imported.items():
        if bound not in used:
            unused.append((lineno, bound, target))
    return sorted(unused)


def find_swallowed_exceptions(tree: ast.Module) -> list:
    """只报"把手放得太宽"的静默处理。

    * bare `except:` → 报；
    * `except Exception:` / `except BaseException:` + 只有 pass/常量 → 报（真会藏 bug）；
    * 明确窄类型（`except ImportError:`、`except (ValueError, OSError):` …）→ 不报：
      那是"能力探测/可选依赖"的正常写法（实测这一条差别很重要：把宽 except 收窄成
      具体类型正是本次修的东西，探针不该再把收窄后的代码当成问题）。
    """
    findings = []
    generous = {"Exception", "BaseException"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        body = node.body
        silent = (
            len(body) == 1 and isinstance(body[0], ast.Pass)
        ) or (
            len(body) == 1 and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
        )
        if node.type is None:
            if silent:
                findings.append((node.lineno, "bare except: 静默吞掉"))
            continue
        if isinstance(node.type, ast.Name) and node.type.id in generous and silent:
            findings.append((node.lineno, f"except {node.type.id}: 静默吞掉（范围过宽）"))
    return findings



def find_prints(tree: ast.Module) -> list:
    findings = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "print"):
            findings.append(node.lineno)
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--fix-imports", action="store_true", help="自动删除未使用的 import 行")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    total_unused = total_swallow = total_print = 0
    syntax_errors = 0
    for path in iter_sources(root):
        source = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            print(f"{path.relative_to(root)}: 语法错误 {exc}")
            syntax_errors += 1
            continue
        rel = path.relative_to(root)
        unused = find_unused_imports(tree)
        swallowed = find_swallowed_exceptions(tree)
        prints = find_prints(tree)

        for lineno, bound, target in unused:
            print(f"{rel}:{lineno}: 未使用的 import '{bound}'（{target}）")
        for lineno, what in swallowed:
            print(f"{rel}:{lineno}: {what}")
        if rel.name not in ("drtcli.py", "main.py") and rel.parts[0] != "tools":      # drtcli 的 print 就是 CLI 的输出层
            for lineno in prints:
                print(f"{rel}:{lineno}: 库里直接 print()（建议走 logging / 回调）")

        total_unused += len(unused)
        total_swallow += len(swallowed)
        total_print += len(prints) if (rel.name not in ("drtcli.py", "main.py") and rel.parts[0] != "tools") else 0

        if args.fix_imports and unused:
            lines = source.splitlines(keepends=True)
            # 只删"整条只有这一个名字"的 import 语句；一行多名字/括号多行导入保守跳过
            single_name_lines = {
                node.lineno for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom)) and len(node.names) == 1
            }
            for lineno, _, _ in sorted(unused, reverse=True):
                if lineno not in single_name_lines:
                    print(f"  -> 跳过 {rel}:{lineno}（该行 import 含多个名字或为多行导入）")
                    continue
                index = lineno - 1
                line = lines[index]
                if line.strip().startswith(("import ", "from ")):
                    lines[index] = ""
            path.write_text("".join(lines), encoding="utf-8")
            print(f"  -> 已删除 {len(unused)} 行未使用 import：{rel}")

    print(
        f"\n合计：未使用 import {total_unused}，吞异常 {total_swallow}，库内 print {total_print}，"
        f"语法错误 {syntax_errors}"
    )
    # 发现问题必须返回非 0，才能当门禁用（早先恒返回 0，CI 里等于没跑）
    return 1 if (total_unused or total_swallow or total_print or syntax_errors) else 0


if __name__ == "__main__":
    sys.exit(main())
