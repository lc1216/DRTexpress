"""仓库布局回归：根目录只保留 git/md/cmd 与子目录，Python 代码统一进 src/。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_repo_root_has_no_python_sources_or_misplaced_configs():
    files = {path.name for path in ROOT.iterdir() if path.is_file()}

    assert not [name for name in files if name.endswith(".py")]
    assert not [name for name in files if name.endswith((".toml", ".ini", ".spec", ".txt"))]
    allowed = {".gitignore", ".gitattributes"}
    allowed |= {name for name in files if name.endswith((".md", ".cmd"))}
    assert files <= allowed, f"根目录出现了布局之外的文件: {sorted(files - allowed)}"
    assert {".gitignore", ".gitattributes", "README.md", "CHANGELOG.md",
            "CODE_REVIEW.md", "Start-DRTexpress.cmd", "drtcli.cmd"} <= files


def test_sources_tests_packaging_and_docs_live_in_their_folders():
    expected = (
        "src/main.py", "src/drtcli.py",
        "src/core/__init__.py", "src/modules/__init__.py", "src/style/__init__.py",
        "tests/conftest.py", "tests/pytest.ini",
        "packaging/DRTexpress.spec", "packaging/rthook_mplconfig.py",
        "packaging/pyproject.toml", "packaging/requirements.txt",
        "scripts/launch.cmd", "docs/Instruction manual.txt",
        "tools/lint_probe.py", "tools/coverage_probe.py",
    )
    for relative in expected:
        assert (ROOT / relative).exists(), relative


def test_launcher_probes_and_runs_the_src_entry_points():
    launch = (ROOT / "scripts" / "launch.cmd").read_text(encoding="ascii")

    assert r"sys.path.insert(0, r'%ROOT%\src'); import main" in launch
    assert r"sys.path.insert(0, r'%ROOT%\src'); import drtcli" in launch
    assert r'"%ROOT%\src\main.py"' in launch
    assert r'"%ROOT%\src\drtcli.py"' in launch
