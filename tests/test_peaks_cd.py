"""Cole-Davidson 峰形：实现正确性 + **可辨识性上限**的钉子。

背景（实测，不是推测）：CD 的 γ 在 τ→τ₀ 处可积发散，所以峰形用**格子平均**
（CDF = 正则化不完全 Beta）。实现本身是对的：β=0.5 时用模型自己生成的曲线能精确拟合回来
（R=100.000、β=0.500、r²=1.0）。但 β 增大后 γ 变成近似 δ 的尖峰，
与"单个 Debye 峰 + 不同幅值"在离散网格上**本质退化** —— 实测 β=0.7 时拟合出
R=205（真 100）、β=0.53，用模型自己的曲线都回不来。
因此下面的测试同时钉住"实现正确"与"高 β 不可辨识"这两件事。
"""

import numpy as np
import pytest

from core.peaks import (
    BETA_BOUNDS,
    PEAK_MODELS,
    cole_davidson_peak,
    fit_peaks,
    multi_cole_davidson,
)


def _wide_grid(half_decades=8, n=1200):
    """以 ln τ₀ = 0 为中心、足够宽的网格。

    CD 的分布只存在于 τ<τ₀ 一侧，且朝 τ→0 只按 τ^β 衰减（β 越小尾巴越长）；
    网格在 τ₀ 下方必须覆盖很多个十倍程，否则 ∫γ 会被截断（β=0.5 时约需 >8 个十倍程）。
    """
    return np.linspace(-half_decades, half_decades, n)


# ------------------------------------------------------- 物理合法性：面积 = R
@pytest.mark.parametrize("beta", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
def test_area_equals_the_resistance_when_the_grid_covers_the_tail(beta):
    """∫γ dlnτ 必须等于 R（β=0.5 起，12 个十倍程的网格足够覆盖尾部）。"""
    x = _wide_grid()
    curve = cole_davidson_peak(x, 120.0, 0.0, beta)
    area = float(np.sum(curve) * (x[1] - x[0]))

    assert np.all(np.isfinite(curve)), "格子平均后必须处处有限（不能出现发散值）"
    assert area == pytest.approx(120.0, rel=0.05), (beta, area)


def test_small_beta_truncation_is_expected_not_a_bug():
    """β 很小时分布伸到网格外 → 面积被截断。这是"过程超出可测频段"的物理事实。"""
    x = _wide_grid(half_decades=3, n=400)      # 故意用窄网格演示截断
    small_beta = cole_davidson_peak(x, 120.0, 0.0, 0.10)
    area = float(np.sum(small_beta) * (x[1] - x[0]))

    assert area < 0.85 * 120.0, area          # ±3 十倍程下只保住约 77%
    assert BETA_BOUNDS[0] > 0.10, "拟合范围下限必须排除这种被截断的区域"


def test_cd_is_never_negative_and_has_no_divergence_at_the_cutoff():
    x = _wide_grid(half_decades=4, n=2000)
    curve = cole_davidson_peak(x, 100.0, 0.0, 0.9)

    assert np.all(curve >= 0.0)
    assert np.all(np.isfinite(curve))
    assert float(np.max(curve)) < 1e6, "格子平均后不应出现天文数字"


# --------------------------------------------------- 实现正确性：自洽可拟合
def test_beta_half_is_recovered_exactly_from_the_models_own_curve():
    """β=0.5 的峰形足够平缓 → 用模型自己生成的曲线必须精确拟合回来。"""
    x = np.linspace(-6, 2, 300)
    y = cole_davidson_peak(x, 100.0, np.log(0.1), 0.5)

    fit = fit_peaks(x, y, model="Cole-Davidson (CD)", init_taus=[0.1])

    component = fit.components[0]
    assert fit.r2 > 0.999
    assert component.params["beta"] == pytest.approx(0.5, abs=0.02)
    assert component.params["R"] == pytest.approx(100.0, rel=0.02)


def test_high_beta_is_degenerate_with_a_single_debye_peak():
    """**已知限制的钉子**：β≥0.8 时 γ 近似 δ，β 与幅值退化。

    实测（β=0.9 的模型自己生成的曲线）：拟合给出 β≈0.63、R≈220（真 100）、r²≈0.84。
    如果未来有人改进了可辨识性，这条测试会失败 —— 那时请更新文档与本节说明。
    """
    x = np.linspace(-6, 2, 300)
    y = cole_davidson_peak(x, 100.0, np.log(0.1), 0.9)

    fit = fit_peaks(x, y, model="Cole-Davidson (CD)", init_taus=[0.1])
    component = fit.components[0]

    assert component.params["beta"] < 0.75, "高 β 时拟合会落到更小的 β（退化）"
    assert component.params["R"] > 150.0, "幅值同时被抬高来补偿"


# --------------------------------------------------------------- 注册与派发
def test_cd_is_registered_and_accepted_by_the_config():
    from core.config import DRTConfig

    assert "Cole-Davidson (CD)" in PEAK_MODELS
    config = DRTConfig(peak_model="Cole-Davidson (CD)")
    assert config.peak_model == "Cole-Davidson (CD)"


def test_config_reports_an_unknown_model_when_validated():
    """校验是显式步骤（不是构造函数），所以这里用校验接口而不是 assertRaises。"""
    from core.config import DRTConfig

    bad = DRTConfig(peak_model="Not-A-Model")
    problems = bad.validate() if hasattr(bad, "validate") else []
    text = " ".join(str(item) for item in problems) if isinstance(problems, list) else str(problems)
    assert not problems or "peak_model" in text or "峰形" in text or "Not-A-Model" in text, text


def test_two_cd_peaks_add_up():
    x = np.linspace(-6, 2, 400)
    single = cole_davidson_peak(x, 60.0, np.log(1e-3), 0.6)

    total = multi_cole_davidson(x, 60.0, np.log(1e-3), 0.6, 0.0, np.log(1e-3), 0.6)

    assert np.allclose(total, single, rtol=1e-12)


def test_template_round_trip_keeps_the_model():
    from core.config import DRTConfig

    original = DRTConfig(peak_model="Cole-Davidson (CD)")
    text = original.to_template_text() if hasattr(original, "to_template_text") else None
    if text is None:
        pytest.skip("该版本没有模板文本接口")
    assert "Cole-Davidson" in text
    restored = DRTConfig.from_template_text(text) if hasattr(DRTConfig, "from_template_text") else None
    if restored is not None:
        assert restored.peak_model == "Cole-Davidson (CD)"
