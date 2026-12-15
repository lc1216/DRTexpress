# core/io.py
"""统一的文件读取层：仪器导出的 EIS 与 GCD 文本文件都从这里进平台。

调用方必须知道的事实：

* `read_eis(path) -> EISData`：返回**降序排列**的频率与复阻抗，`Z''` 已统一为
  标准电化学约定（容性为负）。读取过程中的每一个判断（编码回退、列名映射、
  `-Z''` 取反、丢弃的无效行）都会记进 `notes`，调用方应把它显示给用户。
* `read_gcd(path) -> GCDData`：返回时间、电位与文件头里的电流（解析不到则为 None）。
* 两处都在数据不足或无有效数据时抛 `ValueError`，不做静默兜底。
* 本模块不依赖 Qt / matplotlib，可单独测试与复用。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

MIN_POINTS = 2  # 读取层只要求"至少是一条谱"；能否反演由引擎按 MIN_FREQ_POINTS 判定

# 频率 / 实部 / 虚部 / 模 / 相位的表头关键词（大小写不敏感，允许中文）
_FREQ_TOKENS = ("freq", "frequency", "f/", "hz", "频率")
_EXACT_FREQ_TOKENS = ("f", "hz")
_REAL_TOKENS = ("z'", "zre", "z_re", "zreal", "real", "实部")
_IMAG_TOKENS = ("z''", "zim", "z_im", "zimag", "imag", "虚部")
_MINUS_IMAG_TOKENS = ("-z''", "-zimag", "-z_im", "minus z", "-z''")
_MAG_TOKENS = ("|z|", "zmag", "z_mag", "magnitude", "模")
_PHASE_TOKENS = ("phase", "相位", "theta", "角度")

_CURRENT_PATTERN = re.compile(
    r'current\s*(?:\(a\))?\s*[=:]\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)',
    re.IGNORECASE,
)
# utf-8-sig 放最前：BOM 文件用 "utf-8" 也能解码成功但会在首行留下 \ufeff，
# 于是无表头的首行数值会被当成"表头"丢掉（实测 3 行只读回 2 行）。
_ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "latin-1")


@dataclass
class EISData:
    """一条 EIS 谱：频率降序、Z'' 已统一为容性为负。"""

    freq: np.ndarray
    z_exp: np.ndarray
    notes: list = field(default_factory=list)
    header: list = field(default_factory=list)

    def __len__(self):
        return int(self.freq.size)


@dataclass
class GCDData:
    """一段恒流充放电数据。"""

    time: np.ndarray
    voltage: np.ndarray
    current: float | None = None
    notes: list = field(default_factory=list)


def read_eis(path) -> EISData:
    """读取 EIS 谱（任意分隔符 / 常见编码 / 表头顺序可变）。"""
    text, encoding_note = _read_text(str(path))
    notes = [encoding_note] if encoding_note else []
    rows, header, dropped_rows = _numeric_rows(text)
    if dropped_rows:
        notes.append(f"丢弃 {dropped_rows} 行数值数据（列数少于 3，无法用于 EIS）")

    if not rows:
        raise ValueError(f"未能从 {os.path.basename(str(path))} 解析出数值数据行。")

    matrix = _to_matrix(rows)
    if matrix.shape[1] < 3:
        raise ValueError(
            f"{os.path.basename(str(path))} 只有 {matrix.shape[1]} 列数值，"
            f"至少需要 3 列（频率、实部、虚部）。"
        )

    columns = _map_columns(header, matrix.shape[1], notes)
    freq = matrix[:, columns["freq"]]
    if "real" in columns and "imag" in columns:
        real = matrix[:, columns["real"]]
        imag = matrix[:, columns["imag"]]
    else:
        magnitude = matrix[:, columns["mag"]]
        phase = np.radians(matrix[:, columns["phase"]])
        real = magnitude * np.cos(phase)
        imag = magnitude * np.sin(phase)

    # 只保留正频率，并按降序排列（平台内部约定）
    valid = np.isfinite(freq) & (freq > 0) & np.isfinite(real) & np.isfinite(imag)
    dropped = int((~valid).sum())
    freq, real, imag = freq[valid], real[valid], imag[valid]
    if dropped:
        notes.append(f"丢弃 {dropped} 个无效行（频率非正或含非数值）")

    unique_freq, unique_index = np.unique(freq, return_index=True)
    merged = int(freq.size - unique_freq.size)
    if merged:
        # 不能静默丢点：同一频率出现多次时只保留第一次，必须在说明里写清
        notes.append(
            f"合并了 {merged} 个重复频点（同一频率只保留首次出现的值，共剩 {unique_freq.size} 点）"
        )
    freq, real, imag = unique_freq, real[unique_index], imag[unique_index]
    order = np.argsort(freq)[::-1]
    freq, real, imag = freq[order], real[order], imag[order]

    if freq.size < MIN_POINTS:
        raise ValueError(
            f"{os.path.basename(str(path))} 有效频点只有 {freq.size} 个，少于 {MIN_POINTS} 个，无法使用。"
        )

    z_exp, sign_note = _apply_imaginary_convention(freq, real, imag, header, columns, notes)
    if sign_note:
        notes.append(sign_note)

    return EISData(freq=freq, z_exp=z_exp, notes=notes, header=header)


def read_gcd(path) -> GCDData:
    """读取 GCD 分段文件：时间、电位，以及文件头里的电流（若有）。"""
    text, encoding_note = _read_text(str(path))
    notes = [encoding_note] if encoding_note else []

    current = None
    match = _CURRENT_PATTERN.search(text)
    if match:
        try:
            current = abs(float(match.group(1)))
        except ValueError:
            current = None

    rows, _, dropped_rows = _numeric_rows(text, min_columns=2)
    if dropped_rows:
        notes.append(f"丢弃 {dropped_rows} 行数值数据（列数少于 2，无法用于 GCD）")
    if not rows:
        raise ValueError(f"未能从 {os.path.basename(str(path))} 解析出时间/电位数据行。")

    matrix = _to_matrix(rows)
    return GCDData(time=matrix[:, 0], voltage=matrix[:, 1], current=current, notes=notes)


# ------------------------------------------------------------------ 内部工具
def _read_text(path):
    """按候选编码逐个尝试；返回 (文本, 说明或 None)。"""
    with open(path, "rb") as handle:
        raw = handle.read()

    for encoding in _ENCODINGS:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        note = None if encoding in ("utf-8", "utf-8-sig") else f"文件按 {encoding} 编码解析"
        return text, note
    # 最后兜底：忽略非法字节，但要明确告知
    return raw.decode("utf-8", errors="ignore"), "文件含无法解码的字节，已忽略"


def _split_line(line):
    return line.replace(",", " ").replace("\t", " ").replace(";", " ").split()


def _numeric_rows(text, min_columns=3):
    """返回 (数值行列表, 表头行列表, 被丢弃的数值行数)。表头/注释行会被收集起来用于列名映射。

    第三项用于如实告知"解析为数值但列数不足"的行 —— 早先这些行既不进 rows 也不进 header，
    也不写 notes，数据会无提示缺失。
    """
    rows, header = [], []
    dropped = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "%", "//", "!")):
            continue
        parts = _split_line(line)
        if not parts:
            continue
        try:
            values = [float(part) for part in parts]
        except ValueError:
            header.append(line)
            continue
        if len(values) >= min_columns:
            rows.append(values)  # 保留全部列：列顺序可能被打乱，不能只取前三列
        else:
            dropped += 1
    return rows, header, dropped


def _to_matrix(rows):
    """把可能不等长的数值行补齐成矩阵（缺失处为 NaN）。"""
    width = max(len(row) for row in rows)
    return np.array([row + [np.nan] * (width - len(row)) for row in rows], dtype=float)


def _map_columns(header, column_count, notes):
    """按表头关键词定位列；找不到就退回"前三列 = 频率/实部/虚部"。

    匹配顺序很关键：虚部列名（含 `Z''`）必须先匹配，否则 `Z'` 会以子串形式命中 `Z''`，
    把虚部当成实部——这会让整条谱错位却不报错。
    """
    lowered = " | ".join(header).lower()
    has_named_header = any(
        token in lowered
        for token in _FREQ_TOKENS + _EXACT_FREQ_TOKENS + _REAL_TOKENS + _IMAG_TOKENS
    )
    if not has_named_header:
        notes.append("未识别到表头列名，按前三列（频率、实部、虚部）解析")
        return {"freq": 0, "real": 1, "imag": 2}

    names = [
        name.strip().lower()
        for chunk in header
        for name in re.split(r"[,\t;]", chunk)
        if name.strip()
    ]

    def locate(tokens, exclude=(), exact_first=True):
        if exact_first:
            for position, name in enumerate(names):
                if position not in exclude and name in tokens:
                    return position
        for position, name in enumerate(names):
            if position in exclude:
                continue
            if any(token in name for token in tokens):
                return position
        return None

    imag_index = locate(_IMAG_TOKENS)
    real_index = locate(_REAL_TOKENS, exclude=() if imag_index is None else (imag_index,))
    mag_index = locate(_MAG_TOKENS)
    phase_index = locate(_PHASE_TOKENS)
    freq_index = locate(_EXACT_FREQ_TOKENS)
    if freq_index is None:
        freq_index = locate(_FREQ_TOKENS, exact_first=False)

    if freq_index is None:
        freq_index = 0
        notes.append("表头未给出频率列，按第 1 列作为频率")
    if (real_index is None or imag_index is None) and mag_index is not None and phase_index is not None:
        return {"freq": freq_index, "mag": mag_index, "phase": phase_index}
    if real_index is None or imag_index is None:
        notes.append("表头列名不完整，按前三列（频率、实部、虚部）解析")
        return {"freq": 0, "real": 1, "imag": 2}

    for index in (freq_index, real_index, imag_index):
        if index >= column_count:
            notes.append("表头列数多于数据列数，按前三列解析")
            return {"freq": 0, "real": 1, "imag": 2}
    return {"freq": freq_index, "real": real_index, "imag": imag_index}


def _apply_imaginary_convention(freq, real, imag, header, columns, notes):
    """统一 Z'' 符号：标准约定为容性（Im < 0）。

    判定依据（按可靠性排序）：
    1. 表头明确写着 -Z''（或 -Zim 等）→ 取反；
    2. 绝大多数 Im > 0 且列名只是 Z''/Zim → 说明文件用的是 -Z'' 约定 → 取反并记录；
    3. 其余情况保持原样。
    """
    if "imag" not in columns:
        # 由 |Z| 与相位换算而来：相位为正表示感性，保持原样
        return real + 1j * imag, None

    header_text = " | ".join(header).lower()
    explicit_minus = any(token in header_text for token in _MINUS_IMAG_TOKENS)
    positive_ratio = float(np.mean(imag > 0)) if imag.size else 0.0

    if explicit_minus and positive_ratio > 0.5:
        return real - 1j * imag, "表头为 -Z'' 符号约定，已取反统一为容性为负"
    if not explicit_minus and positive_ratio > 0.8:
        return real - 1j * imag, (
            f"检测到 {positive_ratio * 100:.0f}% 的虚部为正，判定文件使用 -Z'' 符号约定，已取反"
        )
    if explicit_minus and positive_ratio <= 0.5:
        return real + 1j * imag, "表头标注 -Z'' 但数据本身已为负值，未做取反（请核对文件）"
    return real + 1j * imag, None
