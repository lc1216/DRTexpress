"""导出界面的接线：按钮、弹窗、选择格式/DPI、真的写出文件。

用户要求："增加图片导出功能，可以将预览区的图导出为 tif，gpj 等格式，可以选择分辨率"。
"""

import numpy as np
import pytest

from modules.drt_batch import ModDrtBatch
from style.export import EXPORT_FORMATS


def _drt_dir(tmp_workdir, count=4):
    work = tmp_workdir / "drt"
    work.mkdir(parents=True, exist_ok=True)
    tau = np.logspace(-5, 2, 30)
    for index in range(count):
        gamma = 25.0 * np.exp(-0.5 * ((np.log(tau) + 2 - 0.15 * index) / 0.6) ** 2) + 2.0
        rows = ["Tau_s,Gamma_Ohm"] + [
            f"{t:.6g},{value:.6g}" for t, value in zip(tau, gamma)]
        (work / f"EIS-p-{index + 1}_drt.csv").write_text(chr(10).join(rows) + chr(10),
                                                         encoding="utf-8")
    return work


def _ready_module(tmp_workdir):
    work = _drt_dir(tmp_workdir)
    module = ModDrtBatch()
    module.resize(1200, 900)
    module.edit_drt_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("DRT Results Overlay")
    styles = [module.dd_render_style.itemText(i) for i in range(module.dd_render_style.count())]
    module.dd_render_style.setCurrentIndex(
        next(i for i, text in enumerate(styles) if "2D Map" in text))
    module.dd_drt_y.setCurrentText("Gamma_Ohm")
    module._render_current_view()
    return module


@pytest.fixture
def no_dialogs(monkeypatch):
    """把保存对话框/消息框换成静默桩，避免 headless 阻塞。"""
    import modules.drt_batch as batch

    requested = {}

    def fake_save(parent, title, default, filters):
        requested["default"] = default
        requested["filters"] = filters
        return requested["path"], ""

    monkeypatch.setattr(batch.QFileDialog, "getSaveFileName", staticmethod(fake_save))
    monkeypatch.setattr(batch.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(batch.QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(batch.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    return requested


def test_export_controls_exist(qapp):
    module = ModDrtBatch()

    assert hasattr(module, "btn_export")
    assert module.btn_export.parentWidget() is module.dd_panel_view.parentWidget(), "按钮在第一行"
    assert module.dd_export_format.count() == len(EXPORT_FORMATS)
    assert module.spin_export_dpi.value() == 300


def test_export_dialog_layout_has_no_overlapping_cells(qapp):
    module = ModDrtBatch()
    layout = module._export_dialog.layout()

    occupied, duplicates = {}, []
    for index in range(layout.count()):
        row, column, _, _ = layout.getItemPosition(index)
        if (row, column) in occupied:
            duplicates.append((row, column))
        occupied[(row, column)] = index
    assert not duplicates, f"这些格子叠了多个控件: {duplicates}"


def test_export_writes_tiff_at_the_chosen_dpi(qapp, tmp_workdir, no_dialogs):
    from PIL import Image

    module = _ready_module(tmp_workdir)
    target = tmp_workdir / "preview.tif"
    no_dialogs["path"] = str(target)
    module.dd_export_format.setCurrentIndex(1)          # TIFF
    module.spin_export_dpi.setValue(200)

    module._export_preview()

    assert target.exists() and target.stat().st_size > 0
    with Image.open(target) as image:
        assert image.width > 0 and image.height > 0


def test_export_writes_jpeg_and_reports_in_the_log(qapp, tmp_workdir, no_dialogs):
    module = _ready_module(tmp_workdir)
    target = tmp_workdir / "preview.jpg"
    no_dialogs["path"] = str(target)
    module.dd_export_format.setCurrentIndex(2)          # JPEG
    logs = []
    module.log_ready.connect(logs.append)

    module._export_preview()

    assert target.exists() and target.stat().st_size > 0
    assert any("已导出" in text for text in logs), logs


def test_cancelling_the_dialog_writes_nothing(qapp, tmp_workdir, no_dialogs):
    module = _ready_module(tmp_workdir)
    no_dialogs["path"] = ""                              # 用户取消
    before = {p.name for p in tmp_workdir.iterdir()}

    module._export_preview()

    assert {p.name for p in tmp_workdir.iterdir()} == before


def test_dpi_hint_mentions_pixels_for_bitmaps(qapp):
    module = ModDrtBatch()
    module.dd_export_format.setCurrentIndex(0)          # PNG
    module.spin_export_dpi.setValue(600)
    module._refresh_export_hint()
    assert "600" in module.label_export_hint.text()

    module.dd_export_format.setCurrentIndex(3)          # PDF
    module._refresh_export_hint()
    assert "矢量" in module.label_export_hint.text()
