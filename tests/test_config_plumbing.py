"""T2.1 ⇄ T2.2 接线：界面参数 → DRTConfig → 模板 → 批量载入。

这段接线的价值在于：单谱模块写出的模板就是批量模块读入的配置，
中间不再有任何"各用一套默认值"的空间（这正是 R_inf 对不上的病根）。
"""

import numpy as np
import pytest
from PyQt6.QtWidgets import QFileDialog

from core.config import SCHEMA_VERSION, ConfigError, DRTConfig
from modules.drt_batch import ModDrtBatch
from modules.drt_single import ModDrtSingle


def _spectrum(n=45):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5) + 1.0 / (1.0 / 200.0 + 1j * w * 1e-4)
    return f, Z


def test_panel_config_is_valid_and_survives_a_template_round_trip(qapp, tmp_workdir):
    single = ModDrtSingle()
    single.ctrl_panel.cb_diff.setChecked(True)
    single.ctrl_panel.cb_L0.setChecked(True)

    config = single.ctrl_panel.get_config()
    assert config.validate() == [], config.validate()

    path = tmp_workdir / "Sample_Parameters.txt"
    config.to_file(path)
    assert DRTConfig.from_file(path) == config
    assert f"Schema_Version = {SCHEMA_VERSION}" in path.read_text(encoding="utf-8")


def test_batch_loader_accepts_the_template_exported_by_the_single_panel(qapp, tmp_workdir, monkeypatch):
    single = ModDrtSingle()
    single.ctrl_panel.cb_diff.setChecked(True)          # 扩散开关必须能传到批量
    single.ctrl_panel.spin_density.setValue(30)
    exported = single.ctrl_panel.get_config()

    path = tmp_workdir / "Sample_Parameters.txt"
    exported.to_file(path)

    batch = ModDrtBatch()
    logs = []
    batch.log_ready.connect(logs.append)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))

    batch._load_params()

    assert batch.drt_config == exported, "批量载入的配置与单谱导出不一致"
    assert batch.get_active_config().use_diff is True
    assert any("成功加载反演模板" in msg for msg in logs), logs


def test_batch_loader_rejects_a_legacy_template(qapp, tmp_workdir, monkeypatch, no_blocking_dialogs):
    """旧模板（没有 Schema_Version，也没有扩散开关）必须被明确拒绝，而不是静默取默认值。"""
    legacy = tmp_workdir / "Legacy_Parameters.txt"
    legacy.write_text(
        "[Core_Parameters]\nGlobal_Mode = Standard DRT\nUse_L0 = False\nGrid_Density = 20\n",
        encoding="utf-8",
    )

    batch = ModDrtBatch()
    logs = []
    batch.log_ready.connect(logs.append)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(legacy), "")))

    batch._load_params()

    assert batch.drt_config is None, "旧模板不应被接受"
    assert any("Schema_Version" in msg for msg in logs), logs
    assert any(kind == "critical" for kind, _ in no_blocking_dialogs), "未向用户弹出错误"


def test_single_module_inversion_populates_state_with_quality(qapp):
    single = ModDrtSingle()
    f, Z = _spectrum()
    single.data_state.freq = f
    single.data_state.Z_exp = Z
    single.ctrl_panel.enable_processing(True)

    single._start_inversion(single.ctrl_panel.get_config())
    assert single.worker.wait(120000), "反演线程未在超时前结束"
    qapp.processEvents()

    state = single.data_state
    assert state.gamma is not None and np.isfinite(state.gamma).all()
    assert (state.gamma >= 0).all(), "gamma 出现负值"
    assert state.Z_fit is not None
    assert state.quality.get("r2", 0) > 0.999, state.quality
    assert state.C_0 == 0.0 or state.C_0 > 0
    assert single.ctrl_panel.btn_run_inv.isEnabled(), "反演结束后按钮未恢复"
