"""Windows cmd 启动器（Start-DRTexpress.cmd / drtcli.cmd）的回归测试。

Windows 专属：通过 cmd.exe 真正运行包装脚本（CI 的非 Windows 平台自动跳过）。
覆盖：ASCII/CRLF、跨目录启动、参数透传、Python 自动定位与回退、CLI 退出码。
"""

import os
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows cmd launcher")


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1]


def _run(script: pathlib.Path, *args, cwd, env_extra=None, timeout=180):
    env = os.environ.copy()
    for key in ("DRTEXPRESS_DRY_RUN", "DRTEXPRESS_PYTHON", "DRTEXPRESS_CONDA_ENV",
                "DRTEXPRESS_APP_MODE"):
        env.pop(key, None)
    env["DRTEXPRESS_NO_PAUSE"] = "1"
    env.update(env_extra or {})
    return subprocess.run(
        ["cmd.exe", "/d", "/c", str(script), *map(str, args)],
        cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
    )


def _text(result) -> str:
    return result.stdout.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ 文件形态
@pytest.mark.parametrize("relative", ["Start-DRTexpress.cmd", "drtcli.cmd", "scripts/launch.cmd"])
def test_launchers_are_ascii_crlf_batch_files(relative):
    data = (_repo_root() / relative).read_bytes()

    assert data.startswith(b"@echo off")
    data.decode("ascii")                       # cmd 控制台代码页安全
    assert b"\r\n" in data
    assert b"\n" not in data.replace(b"\r\n", b"")  # 全程 CRLF
    assert b"\r\r\n" not in data


# ------------------------------------------------------------------ GUI 启动器
def test_gui_launcher_dry_run_resolves_python_and_passes_args(tmp_workdir):
    result = _run(_repo_root() / "Start-DRTexpress.cmd", "--demo", "hello world",
                  cwd=tmp_workdir, env_extra={"DRTEXPRESS_DRY_RUN": "1"})
    output = _text(result)

    assert result.returncode == 0, output
    assert "[DRTexpress] Mode: gui" in output
    assert "main.py" in output
    assert os.path.join("src", "main.py") in output
    assert "--demo" in output
    assert "hello world" in output          # 含空格的参数保持完整（会被引号包住）
    assert "python" in output.lower()


def test_gui_launcher_honours_drtexpress_python_override(tmp_workdir):
    result = _run(_repo_root() / "Start-DRTexpress.cmd", cwd=tmp_workdir, env_extra={
        "DRTEXPRESS_DRY_RUN": "1",
        "DRTEXPRESS_PYTHON": sys.executable,
    })
    output = _text(result)

    assert result.returncode == 0, output
    assert os.path.normcase(sys.executable) in os.path.normcase(output)
    assert "[DRTexpress] Entry:" in output and "main.py" in output


def test_bad_override_warns_and_falls_back_to_working_python(tmp_workdir):
    result = _run(_repo_root() / "Start-DRTexpress.cmd", cwd=tmp_workdir, env_extra={
        "DRTEXPRESS_DRY_RUN": "1",
        "DRTEXPRESS_PYTHON": str(tmp_workdir / "no_such_python.exe"),
    })
    output = _text(result)

    assert result.returncode == 0, output
    assert "Warning" in output, "显式指定的解释器不可用时应提示并回退"
    assert "main.py" in output


# ------------------------------------------------------------------ CLI 包装
def test_cli_launcher_runs_from_another_directory(tmp_workdir):
    result = _run(_repo_root() / "drtcli.cmd", "presets", cwd=tmp_workdir)
    output = _text(result)

    assert result.returncode == 0, output
    # 预设名带拉丁文字（不依赖控制台编码）：内置预设里必有 Publication / Standard DRT
    assert "Publication" in output or "Standard DRT" in output, output


def test_cli_launcher_propagates_exit_code(tmp_workdir):
    missing = tmp_workdir / "does_not_exist.csv"
    result = _run(_repo_root() / "drtcli.cmd", "inspect", missing, cwd=tmp_workdir)

    assert result.returncode == 1, _text(result)
