# style/export.py
"""把预览图导出为位图/矢量文件（格式与分辨率可选）。

放在 `style/` 里理由同 `colors.py` / `axes.py`：逻辑可单测，界面只负责选文件与传参。

分辨率语义：`dpi` 是**每英寸像素数**。图幅（英寸）由 `figsize` 决定，
所以输出像素 = figsize × dpi。默认 300 dpi 适合投稿；600/1200 适合印刷。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

# (界面标签, 扩展名, matplotlib format, 是否位图)
EXPORT_FORMATS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("PNG 图片 (*.png)", ".png", "png", True),
    ("TIFF 位图 (*.tif, *.tiff)", ".tif", "tif", True),
    ("JPEG 图片 (*.jpg, *.jpeg)", ".jpg", "jpg", True),
    ("PDF 矢量 (*.pdf)", ".pdf", "pdf", False),
    ("SVG 矢量 (*.svg)", ".svg", "svg", False),
    ("EPS 矢量 (*.eps)", ".eps", "eps", False),
)

DEFAULT_FORMAT = "png"
DEFAULT_DPI = 300
MIN_DPI = 30
MAX_DPI = 2400

# 扩展名 -> matplotlib format（含常见别名）
_EXT_TO_FORMAT = {
    ".png": "png",
    ".tif": "tif",
    ".tiff": "tif",
    ".jpg": "jpg",
    ".jpeg": "jpg",
    ".pdf": "pdf",
    ".svg": "svg",
    ".eps": "eps",
    ".ps": "ps",
}


def formats_for_dialog() -> str:
    """拼给 `QFileDialog.getSaveFileName` 的 filter 字符串。"""
    return ";;".join(label for label, _, _, _ in EXPORT_FORMATS)


def format_from_suffix(path) -> Optional[str]:
    """按扩展名推断格式；不认识返回 None。"""
    suffix = Path(str(path)).suffix.lower()
    return _EXT_TO_FORMAT.get(suffix)


def normalize_dpi(dpi) -> int:
    """把 DPI 夹到合理范围（非数字/None 退回默认值）。"""
    try:
        value = int(round(float(dpi)))
    except (TypeError, ValueError):
        return DEFAULT_DPI
    return int(min(MAX_DPI, max(MIN_DPI, value)))


def ensure_suffix(path, fmt: Optional[str] = None) -> Path:
    """补全扩展名：用户只输文件名时，按 `fmt` 补上。

    `fmt` 是 matplotlib format（png/tif/jpg/...），会映射回首选扩展名。

    规则（避免 PNG 数据写进 `.dat` 这种事）：
    * 没有扩展名 → 按 `fmt` 补；
    * 有扩展名但与 `fmt` 不匹配 → **替换**成该格式的首选扩展名；
    * 有扩展名且匹配（例如 `a.tiff` 与 `tif`、`a.jpeg` 与 `jpg`）→ 原样保留。
    """
    target = Path(str(path))
    preferred = {
        "png": ".png", "tif": ".tif", "jpg": ".jpg",
        "pdf": ".pdf", "svg": ".svg", "eps": ".eps", "ps": ".ps",
    }.get(str(fmt).lower() if fmt else "", None)

    if not target.suffix:
        return target.with_suffix(preferred or ".png")
    if preferred and format_from_suffix(target) != str(fmt).lower():
        return target.with_suffix(preferred)
    return target


def export_figure(fig, path, dpi=DEFAULT_DPI, fmt: Optional[str] = None,
                  transparent: bool = False) -> dict:
    """把图形存成文件，返回一份摘要（路径、格式、dpi、字节数）。

    校验：
    * 空路径 → ValueError（不能静默什么也不做）；
    * 不认识的扩展名且没给 `fmt` → ValueError（列出支持的格式）。

    JPEG 不支持透明通道：`transparent=True` 时会退回不透明并给出提示字段。
    """
    if path is None or not str(path).strip():
        raise ValueError("导出路径不能为空")
    target = Path(str(path))
    resolved_fmt = (str(fmt).lower() if fmt else None) or format_from_suffix(target)
    if not resolved_fmt:
        supported = ", ".join(sorted({ext for ext in _EXT_TO_FORMAT}))
        raise ValueError(f"不支持的导出格式：{target.suffix or '(无扩展名)'}；支持 {supported}")

    target = ensure_suffix(target, resolved_fmt)
    target.parent.mkdir(parents=True, exist_ok=True)
    dpi_value = normalize_dpi(dpi)

    jpeg = resolved_fmt in ("jpg", "jpeg")
    use_transparent = bool(transparent) and not jpeg

    # 位图格式用 facecolor 保证白底；矢量格式保留透明设置由调用方决定
    fig.savefig(
        str(target),
        dpi=dpi_value,
        format=resolved_fmt,
        bbox_inches="tight",
        pad_inches=0.05,
        transparent=use_transparent,
        facecolor="white" if not use_transparent else "auto",
    )
    size_bytes = target.stat().st_size if target.exists() else 0
    return {
        "path": str(target),
        "format": resolved_fmt,
        "dpi": dpi_value,
        "bytes": int(size_bytes),
        "transparent": use_transparent,
        "transparent_dropped": bool(transparent) and jpeg,
    }


def describe(result: dict) -> str:
    """给日志/状态栏用的一行摘要。"""
    if not result:
        return "未导出"
    kib = result["bytes"] / 1024.0
    note = "（JPEG 不支持透明，已改为白底）" if result.get("transparent_dropped") else ""
    return (f"已导出 {result['format'].upper()} · {result['dpi']} dpi · "
            f"{kib:.0f} KB → {result['path']}{note}")
