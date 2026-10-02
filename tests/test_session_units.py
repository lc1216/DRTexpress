"""T4.5 会话/可复现记录 与 T4.6 Ω·cm² 面积归一化。

T4.5：批量结果过一阵就没人记得当初用的什么参数。输出目录里固定写两份文件——
人类可读的 `Session_Info.txt`（时间、git 提交、环境、配置、产物清单）与
**能被 `DRTConfig.from_file` 直接读回**的 `Session_Parameters.txt`。

T4.6：面积归一化只发生在**报告层**。拟合必须在实测单位下进行，
否则会改变数值结果、并与下游列名（原位模块读 `R_inf_Ohm`）冲突。
"""

import os

import numpy as np
import pandas as pd
import pytest

from core.config import DRTConfig
from core.inversion import invert
from core.reporting import (
    environment_lines,
    git_revision,
    session_info_text,
    summary_row,
    write_session_files,
)


def _spectrum(n=45, noise=0.002, seed=7):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / 200.0 + 1j * w * 1e-4)
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z * (1.0 + noise * rng.standard_normal(Z.shape))
    return f, Z


def _result():
    return invert(*_spectrum(), DRTConfig(peak_deconv_enabled=True,
                                          peak_tau_positions=(1e-3, 1e-2)))


# ------------------------------------------------------------------- T4.5
def test_git_revision_looks_like_a_commit_hash():
    revision = git_revision()
    assert revision == "unknown" or (len(revision) >= 7 and all(c in "0123456789abcdef" for c in revision)), revision


def test_environment_lines_include_versions():
    text = " ".join(environment_lines())
    assert "python:" in text and "numpy:" in text and "scipy:" in text, text


def test_session_info_contains_time_revision_environment_and_config(tmp_workdir):
    config = DRTConfig(use_L0=True, density=33, area_cm2=2.0)
    text = session_info_text(config, outputs=[tmp_workdir / "a.csv"])

    assert "generated (UTC)" in text
    assert "git revision" in text
    assert "numpy:" in text
    assert "Grid_Density = 33" in text, "配置快照缺失"
    assert "a.csv" in text, "产物清单缺失"


def test_write_session_files_produces_a_loadable_template(tmp_workdir):
    config = DRTConfig(use_C0=True, sparsity_alpha=0.42, area_cm2=1.5, density=25)

    paths = write_session_files(tmp_workdir, config, outputs=[tmp_workdir / "x.csv"])

    assert all(os.path.exists(path) for path in paths), paths
    info_path = tmp_workdir / "Session_Info.txt"
    params_path = tmp_workdir / "Session_Parameters.txt"
    assert "DRTexpress session record" in info_path.read_text(encoding="utf-8")
    # 关键：这是能被程序读回来的配置，而不只是给人看的注释
    assert DRTConfig.from_file(params_path) == config


# ------------------------------------------------------------------- T4.6
def test_no_area_normalisation_columns_when_area_is_zero():
    row = summary_row(_result(), "EIS-p-1.csv", 1, area_cm2=0.0)
    assert row["Area_cm2"] == 0.0
    assert not [key for key in row if key.endswith("_Ohm_cm2")], "未指定面积时不应出现归一化列"


def test_area_normalisation_scales_every_resistance_column():
    result = _result()
    area = 2.5
    raw = summary_row(result, "EIS-p-1.csv", 1, area_cm2=0.0)
    normalised = summary_row(result, "EIS-p-1.csv", 1, area_cm2=area)

    assert normalised["Area_cm2"] == area
    assert normalised["R_inf_Ohm_cm2"] == pytest.approx(raw["R_inf_Ohm"] * area)
    assert normalised["R_diff_phys_Ohm_cm2"] == pytest.approx(raw["R_diff_phys_Ohm"] * area)
    for key in raw:
        if key.startswith("R_Peak_") and not key.endswith("_Err"):
            assert normalised[f"{key}_Ohm_cm2"] == pytest.approx(raw[key] * area), key
    # 原始列必须原样保留：原位模块与既有下游都按这些列名读取。
    # Area_cm2 是唯一按设计改变的列；质量标记必须**不因归一化而改变**
    # （曾因求和把 _cm2 列也算进去而出错，这里作为回归钉子）。
    for key, value in raw.items():
        if key == "Area_cm2":
            continue
        if isinstance(value, float):
            assert normalised[key] == pytest.approx(value), key
        else:
            assert normalised[key] == value, key
    assert normalised["Quality_Flags"] == raw["Quality_Flags"], "归一化改变了质量标记"


def test_area_normalisation_does_not_change_the_fit():
    """归一化只能是报告层换算：拟合结果本身必须逐位不变。"""
    config = DRTConfig(area_cm2=2.5)
    plain = DRTConfig(area_cm2=0.0)
    f, Z = _spectrum()

    with_area = invert(f, Z, config)
    without = invert(f, Z, plain)

    assert np.array_equal(with_area.gamma, without.gamma)
    assert with_area.R_inf == without.R_inf


def test_invalid_area_is_rejected_by_the_config():
    assert DRTConfig(area_cm2=0.0).validate() == []
    assert DRTConfig(area_cm2=2.0).validate() == []
    assert DRTConfig(area_cm2=-1.0).validate(), "负面积必须被拒绝"
