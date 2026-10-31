"""PyInstaller 运行时钩子：给 matplotlib 指定一个**可写的**缓存目录。

背景（实测踩过）：
    冻结后如果 matplotlib 找不到可写的配置/缓存目录，它会退回
    `tempfile.mkdtemp()`；而 %TEMP% 也不可写时，`tempfile.gettempdir()` 会回退到
    当前工作目录 —— 于是 exe 旁边会冒出 `tmpXXXX` 文件夹，里面只有一个
    `fontlist-v390.json`（86 KB）。受限账户、被组策略锁 TEMP 的机器都会这样。

策略（按顺序取第一个可写的）：
    1. %MPLCONFIGDIR%（用户/其它工具已指定就别抢）
    2. %LOCALAPPDATA%\\DRTexpress\\mplconfig（正常安装的首选）
    3. %APPDATA%\\DRTexpress\\mplconfig
    4. %TEMP%\\DRTexpress\\mplconfig
都不可写就保持原状（matplotlib 自己还有回退逻辑，只是会在程序目录留 tmp 文件夹）。

由 DRTexpress.spec 的 runtime_hooks 引入，只在打包版里执行；不打印任何东西。
"""

import os
import tempfile
from pathlib import Path


def _iter_candidates():
    yield os.environ.get("MPLCONFIGDIR")

    for env_key in ("LOCALAPPDATA", "APPDATA"):
        base = os.environ.get(env_key)
        if base:
            yield os.path.join(base, "DRTexpress", "mplconfig")

    temp_base = os.environ.get("TEMP") or os.environ.get("TMP")
    if not temp_base:
        try:
            temp_base = tempfile.gettempdir()
        except OSError:
            temp_base = None
    if temp_base:
        yield os.path.join(temp_base, "DRTexpress", "mplconfig")


def _configure_matplotlib_cache_dir() -> None:
    if os.environ.get("MPLCONFIGDIR"):
        return

    for candidate in _iter_candidates():
        if not candidate:
            continue
        try:
            path = Path(candidate)
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if os.access(str(path), os.W_OK):
            os.environ["MPLCONFIGDIR"] = str(path)
            return


_configure_matplotlib_cache_dir()

_DONE = True
