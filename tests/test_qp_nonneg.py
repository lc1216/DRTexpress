"""非负约束与求解可靠性。

背景（实测）：
* 旧实现用 OSQP 默认/收紧容差，失败后回退到 `eigh(H)` 并把小特征值 clip 到 1e-12；
  在本项目的病态矩阵（cond(H) ≈ 3e11）上，这条回退路径给出的拟合残差比最优解大 4 个数量级
  （干净合成数据 RMS 88 Ω，而最优仅 0.11 Ω）。
* 现实现：OSQP（变量尺度化）+ KKT 校验 + 增广设计 NNLS 兜底。
"""

import numpy as np
import pytest

import core.math_engine as eng
from core.config import DRTConfig
from core.inversion import invert


def _qp_pieces(seed=0, rows=40, n=60):
    """一个解落在边界附近、因而会被容差穿破的非负最小二乘问题。"""
    rng = np.random.default_rng(seed)
    A = np.hstack([np.ones((rows, 1)), rng.standard_normal((rows, n - 1))])
    b = np.ones(rows)
    penalty = np.eye(n) * 1e-6
    return A, b, penalty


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


def test_solver_returns_strictly_non_negative_solution():
    A, b, penalty = _qp_pieces()
    x = eng.solve_nonneg_qp(A, b, penalty, 1e-6, 0)
    assert x.min() >= 0.0, f"求解器返回了负值: min = {x.min():.3e}"


def test_solver_handles_leading_base_columns():
    A, b, penalty = _qp_pieces()
    x = eng.solve_nonneg_qp(A, b, penalty, 1e-6, 2)
    assert x.min() >= 0.0, f"求解器返回了负值: min = {x.min():.3e}"


def test_solver_objective_convention_matches_its_docstring():
    """解析金标：min ||Ax-b||² + λ·xᵀPx + l1ᵀx 的最优解可直接算出。

    A=[[1]], b=[1], P=[[1]], λ=3  →  (x-1)² + 3x²  →  x* = 1/(1+λ) = 0.25。
    若二次项被误当成 0.5·xᵀPx（漏掉因子 2），会得到 2/(1+λ) = 0.5 —— 这是一次真实回归：
    重构时丢了 2H，求解器去解了另一个问题，而自检又发现不了（它满足的是那个错误问题的 KKT）。
    """
    x = eng.solve_nonneg_qp(np.array([[1.0]]), np.array([1.0]), np.array([[1.0]]), 3.0, 0)
    assert x[0] == pytest.approx(0.25, rel=1e-6), f"目标函数约定被改动了: x* = {x[0]}"


def test_solver_handles_linear_shift_analytically():
    """线性项同样要有解析金标：A=[[1]], b=[1], P=[[1]], λ=0, l1=0.5 → x* = 1-0.25 = 0.75。"""
    x = eng.solve_nonneg_qp(
        np.array([[1.0]]), np.array([1.0]), np.array([[1.0]]), 0.0, 0, l1_shift=np.array([0.5])
    )
    assert x[0] == pytest.approx(0.75, rel=1e-6), f"线性项符号或系数有误: x* = {x[0]}"


def test_osqp_path_alone_is_accurate_enough(monkeypatch):
    """阈值取 1e-3 的依据：禁用兜底后，OSQP 单独的解仍必须给出高拟合优度。"""
    def no_fallback(*args, **kwargs):
        raise AssertionError("本用例要求走 OSQP 快速路径，不应触发 NNLS 兜底")

    monkeypatch.setattr(eng, "_nnls_via_augmented_design", no_fallback)
    f, Z = _spectrum(noise=0.002)
    for overrides in ({}, {"use_L0": True, "use_C0": True},
                      {"framework": "Basis Functions", "basis_type": "Gaussian", "use_L0": True, "use_C0": True}):
        result = invert(f, Z, DRTConfig(**overrides))
        assert result.diagnostics["r2"] > 0.999, f"OSQP 单独路径精度不足 {overrides}: {result.diagnostics}"


def test_broken_solver_result_is_rejected_and_fallback_used(monkeypatch):
    """KKT 自检必须能挡住严重失准的解（旧 eigh 回退路径即属此类）。"""
    calls = []

    def broken(P, f):
        calls.append("osqp")
        return np.full(P.shape[0], -1e6)  # 明显非最优，且为负（会被截断成 0）

    monkeypatch.setattr(eng, "_osqp_solution", broken)
    f, Z = _spectrum(noise=0.002)
    result = invert(f, Z, DRTConfig())

    assert calls, "未调用快速求解器"
    assert result.diagnostics["r2"] > 0.999, f"坏解没有被识别并兜底: {result.diagnostics}"


def test_solver_reaches_optimal_fit_on_ill_conditioned_problem():
    """病态问题上必须真正解到位：拟合残差要接近最优（旧回退路径差 4 个数量级）。"""
    f, Z = _spectrum()
    config = DRTConfig()
    result = invert(f, Z, config)

    tau, d_ln_tau, N = eng.generate_tau_grid(f, config.density, config.tau_ext)
    A_re, A_im, n_base_full, scales = eng.build_A_matrix(
        2.0 * np.pi * f, tau, d_ln_tau, False, False
    )
    A = np.vstack([A_re, A_im])
    b = np.concatenate([np.real(Z), np.imag(Z)])

    # 默认配置的基块只有 R_inf 一列，故系数向量为 [R_inf, gamma...]
    mu = np.concatenate([[result.R_inf], result.gamma])
    rms = float(np.sqrt(np.mean((A @ mu - b) ** 2)))
    assert rms < 1.0, f"引擎给出的拟合残差过大（RMS={rms:.3f} Ω），求解器未解到最优"


def test_inversion_gamma_is_non_negative_and_still_fits():
    config = DRTConfig()
    result = invert(*_spectrum(noise=0.002), config)

    assert np.isfinite(result.gamma).all(), "gamma 出现非有限值"
    assert result.gamma.min() >= 0.0, f"gamma 出现负值: min = {result.gamma.min():.3e}"
    assert result.gamma.max() > 1.0, f"截断后 gamma 明显失真: max = {result.gamma.max():.3e}"
    assert np.isfinite(result.R_inf) and result.R_inf > 0, result.R_inf


def test_inversion_recovers_known_two_rc_spectrum():
    """金标回归：合成双 RC 谱（Rs=10，R1=60/τ=6e-4，R2=200/τ=2e-2）的拟合质量。"""
    config = DRTConfig()
    result = invert(*_spectrum(noise=0.002), config)

    total_r = result.R_inf + float(np.sum(result.gamma) * (np.log(result.tau[1]) - np.log(result.tau[0])))
    assert abs(total_r - 270.0) < 12.0, f"总阻抗偏离真值 270 Ω 过多: {total_r:.2f}"
    assert result.diagnostics["r2"] > 0.999, f"拟合优度过低: {result.diagnostics}"
    assert result.z_fit.shape == result.freq.shape
