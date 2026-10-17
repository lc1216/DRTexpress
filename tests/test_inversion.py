"""T2.2：单一反演引擎。

验收标准（阶段二的核心目标）：同一份数据、同一份配置，**单谱路径与批量路径必须
给出逐位一致的结果**。合并之前这是不可能的——两条路径各有一套矩阵组装与默认值，
同一份合成谱的 R_inf 会差出 0.5 Ω。
"""

import numpy as np
import pandas as pd
import pytest

from core.config import DRTConfig
from core.inversion import invert
from core.models import DRTDataState
from core.workers import GlobalInversionWorker
from modules.drt_batch import BatchDRTWorker


def _spectrum(f_min=1e5, f_max=1e-2, n=45, noise=0.0, seed=7):
    f = np.logspace(np.log10(f_min), np.log10(f_max), n)
    w = 2.0 * np.pi * f
    Z = (
        10.0
        + 1.0 / (1.0 / 60.0 + 1j * w * 1e-5)
        + 1.0 / (1.0 / 200.0 + 1j * w * 1e-4)
        + 1j * w * 5e-7
    )
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z * (1.0 + noise * rng.standard_normal(Z.shape))
    return f, Z


def _run_single(f, Z, config):
    state = DRTDataState()
    state.freq = f
    state.Z_exp = Z
    captured = {}
    worker = GlobalInversionWorker(state, config)
    worker.result_ready.connect(lambda result: captured.setdefault("result", result))
    worker.run()
    assert "result" in captured, "单谱路径未产出结果"
    return captured["result"]


def _run_batch(f, Z, config, tmp_workdir):
    csv = tmp_workdir / "EIS-p-1.csv"
    # 用 %.17g 保证 double 精确往返：这里要验证的是"引擎一致"，不是 CSV 精度
    np.savetxt(csv, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    worker = BatchDRTWorker([str(csv)], str(tmp_workdir / "out"), "", config)
    worker.run()
    assert worker.results, "批量路径未产出结果"
    return worker.results[0]


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"use_L0": True, "use_C0": True},
        {"use_diff": True, "tau_diff": 5.0},
        {"reg_kernel": "Standard L2"},
        {"reg_kernel": "TV Regularization", "sparsity_alpha": 0.3},
        {"deriv_order": "1st-order", "use_edge": False},
        {"framework": "Basis Functions", "basis_type": "C2 Matern", "use_L0": True, "use_C0": True},
        {"use_gcv": False, "lam_manual": 0.01},
        {"data_used": "Re Data"},
        {"data_used": "Im Data", "use_L0": True, "use_C0": True},
        {"peak_deconv_enabled": True, "peak_tau_positions": (1e-3, 1e-2)},
    ],
)
def test_single_and_batch_paths_agree_exactly(qapp, tmp_workdir, overrides):
    """同一数据 + 同一配置 → 两条路径逐位一致（这是"单一数据源"的硬指标）。"""
    config = DRTConfig(**overrides).require_valid()
    f, Z = _spectrum(noise=0.002)

    single = _run_single(f, Z, config)
    batch = _run_batch(f, Z, config, tmp_workdir)

    assert np.array_equal(single.tau, batch.tau)
    assert np.array_equal(single.gamma, batch.gamma), f"两条路径的 gamma 不一致（{overrides}）"
    assert single.R_inf == pytest.approx(batch.R_inf, rel=0, abs=0)
    assert single.lam == pytest.approx(batch.lam, rel=0, abs=0)
    assert single.peaks == batch.peaks


def test_invert_reports_fit_quality_and_point_accounting():
    f, Z = _spectrum(noise=0.002)
    result = invert(f, Z, DRTConfig())

    assert result.n_points_used == len(f)
    assert result.n_points_dropped == 0
    assert "r2" in result.diagnostics and "residual_rms" in result.diagnostics
    assert result.diagnostics["r2"] > 0.999, f"干净数据的拟合优度异常低: {result.diagnostics}"
    assert result.diagnostics["residual_rms"] >= 0.0


def test_invert_raises_when_band_leaves_too_few_points():
    f, Z = _spectrum()
    with pytest.raises(ValueError) as excinfo:
        invert(f, Z, DRTConfig(f_min=1e-8, f_max=1e-9))
    assert "频段" in str(excinfo.value) or "频点" in str(excinfo.value)


def test_invert_rejects_invalid_config():
    f, Z = _spectrum()
    with pytest.raises(ValueError):
        invert(f, Z, DRTConfig(density=1))


def test_invert_supports_all_data_sources_without_nan():
    f, Z = _spectrum()
    for data_used in ("Combined Re-Im Data", "Re Data", "Im Data"):
        config = DRTConfig(data_used=data_used, use_L0=True, use_C0=True, use_diff=True)
        result = invert(f, Z, config)
        assert np.isfinite(result.gamma).all(), data_used
        assert (result.gamma >= 0).all(), data_used
        assert np.isfinite(result.R_inf) and result.R_inf > 0, data_used
        assert np.isfinite(result.z_fit).all(), data_used


@pytest.mark.slow
def test_invert_returns_confidence_bounds_when_requested():
    f, Z = _spectrum(noise=0.003)
    result = invert(f, Z, DRTConfig(ci_method="Bootstrap Residuals"))
    assert result.gamma_lower is not None and result.gamma_upper is not None
    assert result.gamma_lower.shape == result.gamma.shape
    assert (result.gamma_upper >= result.gamma_lower).all()


def test_invert_tracks_peaks_at_requested_time_constants():
    f, Z = _spectrum()
    config = DRTConfig(peak_deconv_enabled=True, peak_tau_positions=(1e-3, 1e-2))
    result = invert(f, Z, config)

    assert "R_Peak_1" in result.peaks and "R_Peak_2" in result.peaks
    assert "Tau_Peak_1_Err" in result.peaks
    assert all(np.isfinite(v) for v in result.peaks.values())


def test_invert_applies_frequency_band_and_reports_dropped_points():
    f, Z = _spectrum()  # 1e5 → 1e-2 Hz 共 45 点
    result = invert(f, Z, DRTConfig(f_min=1.0, f_max=1e9))
    assert result.n_points_dropped > 0
    assert result.n_points_used + result.n_points_dropped == len(f)
    assert result.freq.max() <= 1e9 and result.freq.min() >= 1.0


def test_invert_reproduces_the_same_numbers_twice():
    """确定性：同一输入两次调用必须完全一致（GCV 与 QP 都不允许有随机性）。"""
    f, Z = _spectrum(noise=0.002)
    first = invert(f, Z, DRTConfig())
    second = invert(f, Z, DRTConfig())
    assert np.array_equal(first.gamma, second.gamma)
    assert first.lam == second.lam
