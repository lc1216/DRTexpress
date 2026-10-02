"""T3.3：统一的数据读取层（core/io.py）。

要解决的问题（都来自真实仪器导出的文件）：
1. 分隔符不固定（逗号 / 制表符 / 空格），且文件后缀不一定可信（.csv 也可能是制表符分隔）；
2. 编码可能是 UTF-8，也可能是 GBK（中文仪器软件很常见）；
3. 列顺序不固定，但表头通常可识别（Freq / Z' / Z'' / |Z| / Phase）；
4. **Z'' 的符号约定不统一**：有的导出直接给 Z''（容性为负），有的给 -Z''（容性为正）；
   猜错会让整个反演给出错误结论，因此必须显式判定并把判断写进 notes。
"""

import numpy as np
import pytest

from core.io import read_eis, read_gcd


def _write(path, text, encoding="utf-8"):
    path.write_text(text, encoding=encoding)
    return path


def _randles(n=20):
    f = np.logspace(4, -1, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 100.0 + 1j * w * 1e-4)
    return f, Z


# ------------------------------------------------------------------ 分隔符与表头
def test_reads_comma_separated_with_header(tmp_workdir):
    path = _write(tmp_workdir / "a.csv", "Freq/Hz,Z'/ohm,Z''/ohm\n1e4,10.0,-1.5\n1e3,20.0,-3.0\n")
    eis = read_eis(path)

    assert np.allclose(eis.freq, [1e4, 1e3])
    assert np.allclose(eis.z_exp.real, [10.0, 20.0])
    assert np.allclose(eis.z_exp.imag, [-1.5, -3.0])


def test_reads_tab_and_space_separated(tmp_workdir):
    tab = _write(tmp_workdir / "b.txt", "# comment\nf\tZre\tZim\n10\t1.0\t-2.0\n20\t3.0\t-4.0\n")
    space = _write(tmp_workdir / "c.txt", "f Zre Zim\n10 1.0 -2.0\n20 3.0 -4.0\n")

    for path in (tab, space):
        eis = read_eis(path)
        assert np.allclose(eis.freq, [20.0, 10.0]), path.name  # 统一为降序
        assert np.allclose(eis.z_exp.imag, [-4.0, -2.0]), path.name


def test_header_names_win_over_column_order(tmp_workdir):
    """列顺序被打乱时，按表头名映射而不是按位置猜。"""
    path = _write(tmp_workdir / "d.csv", "Z''/ohm,Frequency (Hz),Z'/ohm\n-1.0,1000,5.0\n-2.0,100,6.0\n")
    eis = read_eis(path)

    assert np.allclose(eis.freq, [1000.0, 100.0])
    assert np.allclose(eis.z_exp.real, [5.0, 6.0])
    assert np.allclose(eis.z_exp.imag, [-1.0, -2.0])


def test_magnitude_phase_columns_are_converted(tmp_workdir):
    """只有 |Z| 与相位时，也能还原成 Z' 与 Z''。"""
    path = _write(
        tmp_workdir / "e.csv",
        "Freq/Hz,|Z|/ohm,Phase/deg\n1000,10.0,-45.0\n100,20.0,-30.0\n",
    )
    eis = read_eis(path)

    assert np.allclose(np.abs(eis.z_exp), [10.0, 20.0], rtol=1e-6)
    assert np.allclose(np.degrees(np.angle(eis.z_exp)), [-45.0, -30.0], rtol=1e-6)
    assert (eis.z_exp.imag < 0).all()


# --------------------------------------------------------------- Z'' 符号约定
def test_detects_minus_z_double_prime_convention_and_flips(tmp_workdir):
    """文件给的是 -Z''（容性为正）：必须取反，并在 notes 里说明。"""
    path = _write(tmp_workdir / "f.csv", "Freq/Hz,Z'/ohm,-Z''/ohm\n1e3,10.0,1.5\n100,20.0,3.0\n1e1,30.0,4.0\n")
    eis = read_eis(path)

    assert (eis.z_exp.imag < 0).all(), "未识别 -Z'' 约定"
    assert any("-Z''" in note or "符号" in note for note in eis.notes), eis.notes


def test_positive_imaginary_column_without_sign_hint_is_flipped_with_a_note(tmp_workdir):
    path = _write(tmp_workdir / "g.csv", "f,Zre,Zim\n1e3,10,1.5\n100,20,3.0\n1e1,30,4.0\n")
    eis = read_eis(path)

    assert (eis.z_exp.imag < 0).all()
    assert any("符号" in note for note in eis.notes), eis.notes


def test_standard_negative_imaginary_is_left_alone(tmp_workdir):
    path = _write(tmp_workdir / "h.csv", "f,Zre,Zim\n1e3,10,-1.5\n100,20,-3.0\n1e1,30,-4.0\n")
    eis = read_eis(path)

    assert np.allclose(eis.z_exp.imag, [-1.5, -3.0, -4.0])
    assert not any("取反" in note for note in eis.notes), eis.notes


# ---------------------------------------------------------------------- 编码
def test_falls_back_to_gbk_encoding(tmp_workdir):
    path = tmp_workdir / "i.csv"
    path.write_bytes("频率/Hz,Z'/欧姆,Z''/欧姆\n1000,10.0,-1.5\n100,20.0,-3.0\n".encode("gbk"))
    eis = read_eis(path)

    assert np.allclose(eis.freq, [1000.0, 100.0])
    assert np.allclose(eis.z_exp.imag, [-1.5, -3.0])
    assert any("编码" in note for note in eis.notes), eis.notes


# ---------------------------------------------------------------------- 校验
def test_frequency_is_returned_in_descending_order(tmp_workdir):
    path = _write(tmp_workdir / "j.csv", "f,Zre,Zim\n100,20,-3.0\n1e3,10,-1.5\n1e1,30,-4.0\n")
    eis = read_eis(path)
    assert np.all(np.diff(eis.freq) < 0), eis.freq


def test_non_positive_and_duplicate_frequencies_are_dropped(tmp_workdir):
    path = _write(
        tmp_workdir / "k.csv",
        "f,Zre,Zim\n0,1,-1\n1e3,10,-1.5\n1e3,11,-1.6\n100,20,-3.0\n-5,2,-2\n",
    )
    eis = read_eis(path)

    assert (eis.freq > 0).all()
    assert len(eis.freq) == len(np.unique(eis.freq)) == 2


def test_too_few_points_raises(tmp_workdir):
    path = _write(tmp_workdir / "l.csv", "f,Zre,Zim\n1e3,10,-1.5\n")
    with pytest.raises(ValueError):
        read_eis(path)


def test_unparsable_file_raises_value_error(tmp_workdir):
    path = _write(tmp_workdir / "m.csv", "this is not a spectrum\nnor is this\n")
    with pytest.raises(ValueError):
        read_eis(path)


# ------------------------------------------------------------------ GCD 读取
def test_read_gcd_parses_time_voltage_and_current_header(tmp_workdir):
    path = _write(
        tmp_workdir / "GCD-p-1.csv",
        "Current (A) = 0.0002\nTime/sec, Potential/V\n0,3.0\n10,3.1\n20,3.2\n",
    )
    gcd = read_gcd(path)

    assert np.allclose(gcd.time, [0.0, 10.0, 20.0])
    assert np.allclose(gcd.voltage, [3.0, 3.1, 3.2])
    assert gcd.current == pytest.approx(2e-4)


def test_read_gcd_without_current_reports_none(tmp_workdir):
    path = _write(tmp_workdir / "GCD-n-1.csv", "t,V\n0,3.0\n10,2.9\n")
    gcd = read_gcd(path)

    assert gcd.current is None
    assert len(gcd.time) == 2
