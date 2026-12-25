# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置（目录版，推荐）。

用法（仓库根目录）：

    python -m PyInstaller --noconfirm packaging\DRTexpress.spec

产物：dist/DRTexpress/DRTexpress.exe（整个文件夹一起拷给用户）

为什么默认用目录版：
* 启动快（单文件版每次运行都要把 ~300 MB 解到临时目录）；
* 更容易排查（缺库、杀软误报、崩溃日志都在眼前）；
* 更新时可以只替换变化的 dll/pyd。

想要**单文件**版（一个 exe，拷走即用）就把 EXE(...) 的参数改成
`EXE(pyz, a.scripts, a.binaries, a.datas, [])`（去掉 exclude_binaries 与 COLLECT）。
单文件版运行时要解包到 %TEMP%，若 TEMP 不可写会报
"Failed to create parent directory structure"。

命令行工具 src/drtcli.py 想单独打包：复制本文件，把入口改成 src/drtcli.py、
name 改成 "drtcli"、console 改成 True。
"""

import glob
import os
import sys

from PyInstaller.utils.hooks import collect_submodules

# spec 位于 packaging/，应用源码位于同级的 src/；全部用绝对路径，避免依赖当前目录。
_SPEC_DIR = SPECPATH
_REPO_ROOT = os.path.dirname(_SPEC_DIR)
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# ---------------------------------------------------------------- 本项目模块
_hidden = (
    collect_submodules("core")
    + collect_submodules("modules")
    + collect_submodules("style")
    # osqp 1.x 的求解器后端是独立扩展模块（ext_builtin*.pyd 等），
    # 静态分析看不到，漏收就会在导入时报 "No algebra backend available!"
    + collect_submodules("osqp")
    + collect_submodules("qpsolvers")
)

# ---------------------------------------------------------------- 排除项
# PyQt5/PySide/qtpy：环境里若装了它们，冻结时会报
# "attempt to collect multiple Qt bindings packages"，运行期也可能抢后端。
_excludes = [
    "tkinter",
    "pytest",
    "IPython",
    "notebook",
    "matplotlib.tests",
    "numpy.tests",
    "scipy.tests",
    "PyQt5",
    "PySide2",
    "PySide6",
    "qtpy",
    "pyqtgraph",
    "tables",            # PyTables/HDF5：用不到，且缺 DLL 会刷警告
    "h5py",
    "numba",             # 本项目不用；它会拖进 100 MB 的 llvmlite.dll
    "llvmlite",
]

# ---------------------------------------------------------------- conda 的 DLL
# conda 环境里 scipy/numpy 依赖的 MKL / OpenBLAS / libgfortran 等放在
# <prefix>\Library\bin，PyInstaller 不会自动收集 —— 不收就会在导入
# scipy.sparse.linalg._arpack 时报 "DLL load failed"（本项目实测踩过）。
# 但整目录拷进来会带上一堆用不到的巨型库（实测）：
#   cufft64_11.dll 274 MB、nvrtc64_*.dll 2×86 MB、llvmlite.dll 102 MB …
# 所以按黑名单剔除 CUDA / 图形 / numba 相关 DLL。
_SKIP_DLL = (
    "cufft", "nvrtc", "cublas", "cusparse", "cusolver", "curand", "cudnn",
    "nvToolsExt", "cudart", "nvjpeg", "npp",
)

_binaries = []
_conda_bin = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(_conda_bin):
    for dll in glob.glob(os.path.join(_conda_bin, "*.dll")):
        if any(token in os.path.basename(dll).lower() for token in _SKIP_DLL):
            continue
        _binaries.append((dll, "."))

a = Analysis(
    [os.path.join(_SRC_DIR, "main.py")],
    pathex=[_SRC_DIR],
    binaries=_binaries,
    datas=[],                       # 项目无 qss/图标等外部资源
    hiddenimports=_hidden,
    hookspath=[],
    hooksconfig={},
    # 把 matplotlib 缓存指到 %LOCALAPPDATA%，避免在程序目录生成 tmpXXXX
    runtime_hooks=[os.path.join(_SPEC_DIR, "rthook_mplconfig.py")],
    excludes=_excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DRTexpress",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                      # 不用 UPX：常被杀软误报
    console=False,                  # GUI 程序，不弹黑窗
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="DRTexpress",
)
