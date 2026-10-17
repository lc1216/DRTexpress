"""EIS 点一律保留：绘图不稀疏化标记，读取层的任何"少点"都要如实报告。

用户要求："eis点不要删减，每个点都要"。
- 之前 Nyquist 叠加用 `markevery=step`（每约 12 点才标一个），看起来像点被删了；
- 读取层还有一处**真的会少点**：同一频率出现多次时只保留第一次（去重），
  过去是**静默**的 —— 现在写入 `notes`，并由批量模块打到平台日志。
"""

import numpy as np
import pytest

from core.io import read_eis
from modules.drt_batch import ModDrtBatch

NYQUIST_STYLE = "Nyquist Overlay (序列彩色叠加)"


def _spectrum(n=40):
    freq = np.logspace(4, -1, n)
    omega = 2.0 * np.pi * freq
    z = 5.0 + 300.0 / (1 + (1j * omega * 0.05) ** 0.85)
    return freq, z


def _write(path, freq, z, duplicate_rows=()):
    rows = ["Freq/Hz,Z'/ohm,Z''/ohm"]
    for index, (f, zi) in enumerate(zip(freq, z)):
        rows.append(f"{f:.6g},{zi.real:.6g},{zi.imag:.6g}")
        if index in duplicate_rows:
            # 同一频率写第二次（典型来源：分段测量的接缝处重复记录）
            rows.append(f"{f:.6g},{zi.real * 1.01:.6g},{zi.imag * 0.99:.6g}")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(rows) + "\n")


def test_nyquist_overlay_marks_every_single_point(qapp, tmp_workdir):
    work = tmp_workdir / "pts"
    work.mkdir(parents=True, exist_ok=True)
    freq, z = _spectrum(40)
    _write(work / "EIS-p-1.csv", freq, z)

    module = ModDrtBatch()
    module.resize(1000, 800)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    module._render_current_view()

    line = module.ax.lines[0]
    assert len(line.get_xdata()) == 40, len(line.get_xdata())
    assert line.get_markevery() is None, "标记不应被稀疏化（markevery=None 表示每个点都标）"


def test_duplicate_frequencies_are_merged_and_reported(tmp_workdir):
    freq, z = _spectrum(30)
    path = tmp_workdir / "EIS-p-1.csv"
    _write(path, freq, z, duplicate_rows=(5, 6, 7))

    eis = read_eis(path)

    assert eis.freq.size == 30, "同一频率只保留第一次，30 个唯一频点"
    joined = " ".join(eis.notes)
    assert "重复" in joined and "3" in joined, eis.notes


def test_batch_log_shows_the_read_notes(qapp, tmp_workdir):
    work = tmp_workdir / "pts"
    work.mkdir(parents=True, exist_ok=True)
    freq, z = _spectrum(30)
    _write(work / "EIS-p-1.csv", freq, z, duplicate_rows=(3, 4))

    module = ModDrtBatch()
    module.resize(1000, 800)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    messages = []
    module.log_ready.connect(messages.append)

    module._render_current_view()

    assert any("读取说明" in message for message in messages), messages
    assert any("重复" in message for message in messages), messages


def test_no_note_is_emitted_for_a_clean_file(qapp, tmp_workdir):
    """干净文件不该刷"读取说明"，否则日志会被噪声淹没。"""
    work = tmp_workdir / "clean"
    work.mkdir(parents=True, exist_ok=True)
    freq, z = _spectrum(20)
    _write(work / "EIS-p-1.csv", freq, z)

    module = ModDrtBatch()
    module.resize(1000, 800)
    module.edit_pre_dir.setText(str(work))
    module.dd_panel_view.setCurrentText("EIS Data Overlay")
    module.dd_render_style.setCurrentText(NYQUIST_STYLE)
    messages = []
    module.log_ready.connect(messages.append)

    module._render_current_view()

    assert not any("读取说明" in message for message in messages), messages
