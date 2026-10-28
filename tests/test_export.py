"""导出预览图：格式与分辨率（DPI）可选。

用户要求："增加图片导出功能，可以将预览区的图导出为 tif，gpj 等格式，可以选择分辨率"。
（"gpj" 按 JPEG 理解。）

逻辑在 `style/export.py`：格式表、DPI 夹取、扩展名补全、保存与摘要。
"""

import matplotlib
import pytest

matplotlib.use("Agg")

from matplotlib.figure import Figure

from style.export import (
    DEFAULT_DPI,
    EXPORT_FORMATS,
    describe,
    ensure_suffix,
    export_figure,
    format_from_suffix,
    formats_for_dialog,
    normalize_dpi,
)


def _figure():
    fig = Figure(figsize=(3.0, 2.0), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot([0.0, 1.0], [0.0, 1.0])
    ax.set_title("t")
    return fig


# ---------------------------------------------------------------- 格式表
def test_formats_cover_tiff_and_jpeg():
    formats = {fmt for _, _, fmt, _ in EXPORT_FORMATS}

    assert {"png", "tif", "jpg", "pdf", "svg"} <= formats
    assert "png" in formats_for_dialog()
    assert "tif" in formats_for_dialog() or "tiff" in formats_for_dialog()


def test_suffix_mapping_and_aliases():
    assert format_from_suffix("a.TIF") == "tif"
    assert format_from_suffix("a.tiff") == "tif"
    assert format_from_suffix("a.JPEG") == "jpg"
    assert format_from_suffix("a.unknown") is None


def test_ensure_suffix_adds_extension_from_format():
    assert ensure_suffix("figure") == ensure_suffix("figure", "png")
    assert ensure_suffix("figure", "tif").suffix == ".tif"
    assert ensure_suffix("figure", "jpg").suffix == ".jpg"
    assert ensure_suffix("figure.png").suffix == ".png", "已有扩展名不应被覆盖"


# ---------------------------------------------------------------- DPI
def test_dpi_is_clamped_and_defaults_are_sane():
    assert DEFAULT_DPI == 300
    assert normalize_dpi(None) == DEFAULT_DPI
    assert normalize_dpi("abc") == DEFAULT_DPI
    assert normalize_dpi(5) >= 30
    assert normalize_dpi(99999) <= 2400
    assert normalize_dpi(600) == 600


# ---------------------------------------------------------------- 导出
@pytest.mark.parametrize("suffix", [".png", ".tif", ".jpg", ".pdf", ".svg"])
def test_export_writes_a_real_file(tmp_workdir, suffix):
    target = tmp_workdir / f"figure{suffix}"

    result = export_figure(_figure(), target, dpi=150)

    assert target.exists() and target.stat().st_size > 0
    assert result["bytes"] > 0
    assert result["dpi"] == 150
    assert "已导出" in describe(result)


def test_dpi_changes_the_pixel_size(tmp_workdir):
    """分辨率必须真的影响输出：3 inch × 150 dpi = 450 px 宽。"""
    from PIL import Image

    low = tmp_workdir / "low.png"
    high = tmp_workdir / "high.png"
    export_figure(_figure(), low, dpi=100)
    export_figure(_figure(), high, dpi=200)

    with Image.open(low) as image_low, Image.open(high) as image_high:
        assert image_high.width > image_low.width
        # bbox_inches='tight' 会裁边，所以只比较倍数关系与数量级
        ratio = image_high.width / image_low.width
        assert 1.6 < ratio < 2.4, ratio


def test_unknown_extension_without_format_is_rejected(tmp_workdir):
    with pytest.raises(ValueError) as error:
        export_figure(_figure(), tmp_workdir / "figure.xyz")
    assert "不支持" in str(error.value)


def test_empty_path_is_rejected():
    with pytest.raises(ValueError):
        export_figure(_figure(), "")


def test_explicit_format_can_override_the_suffix(tmp_workdir):
    target = tmp_workdir / "figure.dat"

    result = export_figure(_figure(), target, dpi=120, fmt="png")

    assert result["format"] == "png"
    assert (tmp_workdir / "figure.png").exists()


def test_jpeg_drops_transparency_with_a_note(tmp_workdir):
    result = export_figure(_figure(), tmp_workdir / "f.jpg", dpi=120, transparent=True)

    assert result["transparent"] is False
    assert result["transparent_dropped"] is True
    assert "JPEG" in describe(result)
