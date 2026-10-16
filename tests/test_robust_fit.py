"""第三片 A：稳健噪声模型（Huber IRLS 加权）。

动机：EIS 里常有一两个坏频点（低频漂移、接触不良、仪器跳点）。等方差高斯假设下，
这些点会把整条 DRT 拉偏，而它们的残差本来是会"喊出来"的 —— 只要给它们降权。

做法：IRLS 加 Huber 权重 `w_i = 1 (|r_i| ≤ k·s) else k·s/|r_i|`，
尺度 `s = 1.4826·MAD(r)`（对离群点稳健的尺度估计），λ 仍由初始 GCV 选定。
**不引入 MCMC**（延续既有决定）。

要求：默认（Gaussian）路径逐位不变；Huber 下必须能**指出**哪些频点被降权。
"""

import numpy as np
import pytest

from core.config import DRTConfig
from core.inversion import invert


def _spectrum(taus=(1e-5, 1e-4), resistances=(60.0, 200.0), n=45, noise=0.001, seed=7):
    f = np.logspace(5, -2, n)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1j * w * 5e-7
    for tau, resistance in zip(taus, resistances):
        Z = Z + 1.0 / (1.0 / resistance + 1j * w * tau)
    if noise:
        rng = np.random.default_rng(seed)
        Z = Z * (1.0 + noise * rng.standard_normal(Z.shape))
    return f, Z


def _with_outlier(f, Z, index, factor=1.8):
    """把某个频点整体放大 —— 典型的一两个坏点。"""
    spoiled = Z.copy()
    spoiled[index] = spoiled[index] * factor
    return spoiled


# ------------------------------------------------------------------ 默认行为
def test_gaussian_is_the_default_and_unchanged():
    f, Z = _spectrum()
    default = invert(f, Z, DRTConfig())
    explicit = invert(f, Z, DRTConfig(noise_model="Gaussian"))

    assert np.array_equal(default.gamma, explicit.gamma)
    assert default.diagnostics.get("noise_model", "Gaussian") == "Gaussian"
    assert "robust_weights" not in default.diagnostics, "默认路径不应产生稳健权重"


def test_config_accepts_and_validates_the_new_fields():
    assert DRTConfig(noise_model="Huber (robust)").validate() == []
    assert DRTConfig(noise_model="Huber (robust)", huber_k=1.345).validate() == []
    assert DRTConfig(noise_model="Magic").validate(), "未知噪声模型必须被拦下"
    assert DRTConfig(huber_k=0.0).validate(), "huber_k 必须为正"


# ------------------------------------------------------------------ 稳健拟合
def test_outlier_is_downweighted_and_identified():
    f, Z = _spectrum()
    outlier_index = 12
    spoiled = _with_outlier(f, Z, outlier_index, factor=1.8)

    result = invert(f, spoiled, DRTConfig(noise_model="Huber (robust)"))

    weights = result.diagnostics["robust_weights"]
    assert weights.shape == (2 * len(f),) or weights.shape == (len(f),), weights.shape
    assert np.all(weights > 0) and np.all(weights <= 1.0 + 1e-12)

    # 被注入坏点的那一个频率，其权重必须明显低于中位数
    per_point = weights.reshape(-1, len(f)) if weights.size == 2 * len(f) else weights[None, :]
    column = np.min(per_point[:, outlier_index])
    assert column < 0.5, f"坏点未被降权: 权重 {column:.3f}"
    assert result.diagnostics["n_downweighted"] >= 1


def test_robust_fit_is_better_at_the_good_points_and_ignores_the_bad_ones():
    """稳健加权会**主动放弃**坏点，因此"整体 RMS 变差"是正常的，不能拿它当判据。

    真正该看的两件事：
    1. **好点上的残差更小**（拟合不再被坏点拖偏）；
    2. 坏点上的残差**更大**（稳健解不追随坏点）。
    """
    f, Z = _spectrum()
    bad = [12, 30]
    spoiled = _with_outlier(f, Z, bad[0], factor=1.8)
    spoiled = _with_outlier(f, spoiled, bad[1], factor=0.6)

    plain = invert(f, spoiled, DRTConfig())
    robust = invert(f, spoiled, DRTConfig(noise_model="Huber (robust)"))

    # 用实际参与拟合的频率定位坏点（频段裁剪可能丢点，不能直接用原数组下标）
    keep = np.array([np.argmin(np.abs(plain.freq - f[index])) for index in bad])
    good = np.ones(plain.freq.size, dtype=bool)
    good[keep] = False

    residual_plain = np.abs(plain.z_fit - spoiled[[np.argmin(np.abs(f - value)) for value in plain.freq]])
    residual_robust = np.abs(robust.z_fit - spoiled[[np.argmin(np.abs(f - value)) for value in robust.freq]])

    assert np.median(residual_robust[good]) < np.median(residual_plain[good]), (
        f"好点残差未改善: {np.median(residual_robust[good]):.4g} vs {np.median(residual_plain[good]):.4g}"
    )
    assert np.median(residual_robust[keep]) > np.median(residual_plain[keep]), (
        "稳健解不应追随坏点"
    )


def test_robust_fit_on_clean_data_stays_close_to_the_plain_fit():
    """没有坏点时不应把好点也压下去（权重应接近 1）。"""
    f, Z = _spectrum()
    plain = invert(f, Z, DRTConfig())
    robust = invert(f, Z, DRTConfig(noise_model="Huber (robust)"))

    weights = robust.diagnostics["robust_weights"]
    assert float(np.median(weights)) > 0.9, f"干净数据被过度降权: 中位权重 {np.median(weights):.3f}"
    assert robust.diagnostics["residual_rms"] <= plain.diagnostics["residual_rms"] * 1.5


def test_robust_fit_is_deterministic_and_reports_iterations():
    f, Z = _spectrum()
    spoiled = _with_outlier(f, Z, 12)
    config = DRTConfig(noise_model="Huber (robust)")

    first = invert(f, spoiled, config)
    second = invert(f, spoiled, config)

    assert np.array_equal(first.gamma, second.gamma)
    assert np.array_equal(first.diagnostics["robust_weights"], second.diagnostics["robust_weights"])
    assert 1 <= first.diagnostics["robust_iterations"] <= 10


def test_robust_mode_is_recorded_in_the_summary_row():
    from core.reporting import quality_flags, summary_row

    f, Z = _spectrum()
    spoiled = _with_outlier(f, Z, 12, factor=1.8)
    result = invert(f, spoiled, DRTConfig(noise_model="Huber (robust)",
                                          peak_deconv_enabled=True, peak_tau_positions=(1e-3,)))

    row = summary_row(result, "EIS-p-1.csv", 1)
    assert row["Downweighted_Points"] == result.diagnostics["n_downweighted"]
    assert any("降权" in flag for flag in quality_flags(row)), row


# ------------------------------------------------------- 界面入口（防漂移）
def test_noise_model_dropdown_matches_the_config_enum(qapp):
    """曾经出现过"配置接受、引擎实现、界面选不到"的缺口（CI 下拉）；这里主动钉住。"""
    from core.config import available_noise_models
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    panel = module.ctrl_panel

    shown = [panel.dd_noise_model.itemText(i) for i in range(panel.dd_noise_model.count())]
    assert shown == list(available_noise_models()), shown

    panel.dd_noise_model.setCurrentText("Huber (robust)")
    panel.spin_huber_k.setValue(1.2)
    config = panel.get_config()
    assert config.noise_model == "Huber (robust)"
    assert config.huber_k == pytest.approx(1.2)
    assert config.validate() == []
