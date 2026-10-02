"""T2.1：统一参数 schema。

契约（调用方必须知道的事实）：
- `to_text()` 写出的模板自带 `Schema_Version`，且**包含全部模型字段**；
- `from_text()` 对旧版/缺字段/非法值的模板一律抛 `ConfigError`，绝不静默取默认值；
- `validate()` 返回问题清单（空列表 = 可用），供 UI 直接展示。
"""

import pytest

from core.config import SCHEMA_VERSION, ConfigError, DRTConfig


def _custom_config() -> DRTConfig:
    """一份与默认值处处不同的配置，用于验证字段没有在往返中被丢掉。"""
    return DRTConfig(
        mode="Bayesian DRT",
        framework="Basis Functions",
        data_used="Im Data",
        use_L0=True,
        use_C0=True,
        use_diff=True,
        tau_diff=12.5,
        reg_kernel="TV Regularization",
        sparsity_alpha=0.42,
        deriv_order="1st-order",
        use_edge=False,
        basis_type="C2 Matern",
        rbf_shape="Shape Factor",
        rbf_val=3.5,
        use_gcv=False,
        lam_manual=0.02,
        density=35,
        tau_ext=2500.0,
        f_min=0.5,
        f_max=5e4,
        bayes_method="ARD Regression (Sklearn)",
        ard_max_iter=120,
        ard_tol=0.005,
        ci_method="Bayesian Posterior",
        peak_deconv_enabled=True,
        peak_tau_positions=(1e-3, 0.1),
    )


def test_text_round_trip_preserves_every_field():
    original = _custom_config()

    text = original.to_text()
    assert f"Schema_Version = {SCHEMA_VERSION}" in text, "模板必须自带 schema 版本号"
    assert "Use_Diff_Model = True" in text, "扩散模型开关必须进入模板（原实现漏掉了它）"
    assert "Tau_Diff = 12.5" in text

    restored = DRTConfig.from_text(text)
    assert restored == original, "模板往返后字段发生了变化"


def test_default_round_trip_is_stable():
    assert DRTConfig.from_text(DRTConfig().to_text()) == DRTConfig()


def test_template_without_schema_version_is_rejected_with_actionable_message():
    legacy = "\n".join(
        [
            "[Core_Parameters]",
            "Global_Mode = Standard DRT",
            "Use_L0 = False",
        ]
    )
    with pytest.raises(ConfigError) as excinfo:
        DRTConfig.from_text(legacy)
    message = str(excinfo.value)
    assert "Schema_Version" in message and "重新导出" in message, message


def test_template_missing_a_model_field_is_rejected_and_names_it():
    text = DRTConfig().to_text()
    broken = "\n".join(
        line for line in text.splitlines() if not line.startswith("Use_Diff_Model")
    )
    with pytest.raises(ConfigError) as excinfo:
        DRTConfig.from_text(broken)
    assert "Use_Diff_Model" in str(excinfo.value)


def test_unknown_schema_version_is_rejected():
    text = DRTConfig().to_text().replace(f"Schema_Version = {SCHEMA_VERSION}", "Schema_Version = 99")
    with pytest.raises(ConfigError) as excinfo:
        DRTConfig.from_text(text)
    assert "99" in str(excinfo.value)


def test_invalid_value_is_rejected_with_the_key_name():
    text = DRTConfig().to_text().replace("Grid_Density = 20", "Grid_Density = not_a_number")
    with pytest.raises(ConfigError) as excinfo:
        DRTConfig.from_text(text)
    assert "Grid_Density" in str(excinfo.value)


@pytest.mark.parametrize(
    "kwargs, expected_fragment",
    [
        ({"density": 1}, "Grid_Density"),
        ({"sparsity_alpha": 1.7}, "Sparsity_Alpha"),
        ({"f_min": 100.0, "f_max": 1.0}, "f_min"),
        ({"reg_kernel": "Magic"}, "Reg_Kernel"),
        ({"data_used": "Both"}, "Data_Used"),
        ({"deriv_order": "3rd-order"}, "Deriv_Order"),
        ({"framework": "Neural"}, "Framework"),
        ({"mode": "Standard DRT", "ci_method": "Bayesian Posterior"}, "CI_Method"),
        ({"mode": "Bayesian DRT", "ci_method": "KKT Active Set"}, "CI_Method"),
        ({"tau_diff": -1.0, "use_diff": True}, "Tau_Diff"),
        ({"peak_deconv_enabled": True, "peak_tau_positions": (0.0, 1.0)}, "Peak_Tau_Positions"),
    ],
)
def test_validate_reports_problems_and_from_text_refuses_to_load_them(kwargs, expected_fragment):
    config = DRTConfig(**kwargs)
    problems = config.validate()
    assert any(expected_fragment in p for p in problems), f"{kwargs} 未产生预期问题: {problems}"

    with pytest.raises(ConfigError) as excinfo:
        DRTConfig.from_text(config.to_text())
    assert expected_fragment in str(excinfo.value)


def test_file_round_trip_uses_utf8(tmp_workdir):
    path = tmp_workdir / "Sample_Parameters.txt"
    config = _custom_config()

    config.to_file(path)
    assert path.read_text(encoding="utf-8").startswith("#"), "模板应有文件头注释"

    assert DRTConfig.from_file(path) == config


def test_rejects_unknown_keys_with_a_hint_so_typos_are_caught():
    text = DRTConfig().to_text().replace("Use_Edge = True", "Use_Edges = True")
    with pytest.raises(ConfigError) as excinfo:
        DRTConfig.from_text(text)
    message = str(excinfo.value)
    assert "Use_Edges" in message or "Use_Edge" in message, message
