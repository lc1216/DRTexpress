"""EIS 等效电路拟合：CNLS 核心（四个电路模型/加权/指标）与拟合界面。"""

import numpy as np
import pandas as pd
import pytest

from core.circuit_fit import (
    CIRCUIT_MODELS, CIRCUIT_MODEL_CHOICES, DEFAULT_MODEL_KEY, WEIGHTINGS,
    export_fit_curve, fit_circuit,
)


def _write_eis_csv(path, freq, z):
    rows = ["Freq,Zre,Zim"] + [
        f"{f:.12g},{zi.real:.12g},{zi.imag:.12g}" for f, zi in zip(freq, z)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _r_rq(f, rs=10.0, rct=150.0, tau=1e-3, alpha=0.85):
    w = 2.0 * np.pi * f
    return rs + rct / (1.0 + (1j * w * tau) ** alpha)


def _r_rc(f, rs=4.8, rct=150.0, cdl=2.0e-4):
    w = 2.0 * np.pi * f
    return rs + 1.0 / (1.0 / rct + 1j * w * cdl)


# ---------------------------------------------------------------- 核心拟合
def test_r_rc_recovers_the_pictured_circuit_parameters():
    """图示电路：Rs 串联 (R_CT ∥ C_DL)，用导纳并联公式写参考 Z 并精确恢复参数。"""
    f = np.logspace(5, -2, 60)
    z = _r_rc(f)

    result = fit_circuit(f, z, "R(RC)")

    assert result.success is True
    assert result.model_key == "R(RC)"
    assert result.params["Rs"] == pytest.approx(4.8, rel=1e-4)
    assert result.params["Rct"] == pytest.approx(150.0, rel=1e-4)
    assert result.params["Cdl"] == pytest.approx(2.0e-4, rel=1e-4)
    assert result.r2 == pytest.approx(1.0, abs=1e-8)
    assert result.dof == 2 * len(f) - 3
    assert result.success and result.n_starts > 1
    for name in ("Rs", "Rct", "Cdl"):
        assert np.isfinite(result.stderr[name]) and result.stderr[name] >= 0.0
    assert set(result.derived) == {"f0_1_Hz"}
    assert result.derived["f0_1_Hz"] == pytest.approx(1.0 / (2 * np.pi * 150.0 * 2.0e-4))
    assert [row[0] for row in result.derived_rows()] == ["f0 (branch 1)"]
    assert "R(RC)" in "\n".join(result.summary_lines())
    # 核心默认模型也切到图示 RC 电路。
    assert DEFAULT_MODEL_KEY == "R(RC)"
    assert fit_circuit(f, z).model_key == "R(RC)"


def test_r_rq_recovers_exact_synthetic_parameters():
    f = np.logspace(5, -2, 55)
    z = _r_rq(f)

    result = fit_circuit(f, z, "R(RQ)")

    assert result.success is True
    assert result.model_key == "R(RQ)"
    assert result.params["Rs"] == pytest.approx(10.0, rel=1e-4)
    assert result.params["Rct"] == pytest.approx(150.0, rel=1e-4)
    assert result.params["tau"] == pytest.approx(1e-3, rel=1e-4)
    assert result.params["alpha"] == pytest.approx(0.85, rel=1e-4)
    assert result.r2 == pytest.approx(1.0, abs=1e-8)
    assert result.rmse == pytest.approx(0.0, abs=1e-5)
    assert result.dof == 2 * len(f) - 4
    assert result.n_starts > 1
    for name in ("Rs", "Rct", "tau", "alpha"):
        assert np.isfinite(result.stderr[name]) and result.stderr[name] >= 0.0
    # 派生量：f0 = 1/(2πτ)，Q = τ^α / Rct
    assert result.derived["f0_1_Hz"] == pytest.approx(1.0 / (2 * np.pi * 1e-3), rel=1e-4)
    assert result.derived["Q1"] == pytest.approx((1e-3 ** 0.85) / 150.0, rel=1e-3)
    labels = [row[0] for row in result.derived_rows()]
    assert any("f0" in label for label in labels) and any("CPE Q" in label for label in labels)
    summary = "\n".join(result.summary_lines())
    assert "R(RQ)" in summary and "R2" in summary and "Rs" in summary


def test_two_zarc_model_recovers_both_branches():
    f = np.logspace(5, -2, 60)
    w = 2.0 * np.pi * f
    z = (8.0 + 60.0 / (1.0 + (1j * w * 1e-4) ** 0.90)
         + 120.0 / (1.0 + (1j * w * 5e-3) ** 0.75))

    result = fit_circuit(f, z, "R(RQ)(RQ)")

    assert result.success is True
    expected = {"Rs": 8.0, "R1": 60.0, "tau1": 1e-4, "alpha1": 0.90,
                "R2": 120.0, "tau2": 5e-3, "alpha2": 0.75}
    for name, value in expected.items():
        assert result.params[name] == pytest.approx(value, rel=2e-3), name
    assert result.r2 == pytest.approx(1.0, abs=1e-8)
    assert set(result.derived) == {"f0_1_Hz", "Q1", "f0_2_Hz", "Q2"}
    assert result.derived["Q1"] == pytest.approx((1e-4 ** 0.90) / 60.0, rel=2e-2)


def test_randles_warburg_model_recovers_warburg_coefficient():
    f = np.logspace(5, -2, 60)
    w = 2.0 * np.pi * f
    z = 12.0 + 80.0 / (1.0 + (1j * w * 4e-4) ** 0.88) + 25.0 / np.sqrt(1j * w)

    result = fit_circuit(f, z, "R(RQ)W")

    assert result.success is True
    assert result.params["Rs"] == pytest.approx(12.0, rel=2e-3)
    assert result.params["Rct"] == pytest.approx(80.0, rel=2e-3)
    assert result.params["tau"] == pytest.approx(4e-4, rel=2e-3)
    assert result.params["alpha"] == pytest.approx(0.88, rel=2e-3)
    assert result.params["sigma_w"] == pytest.approx(25.0, rel=2e-3)
    assert result.r2 == pytest.approx(1.0, abs=1e-8)


def test_catalogue_exposes_four_models_with_rc_default_and_three_weightings():
    keys = [key for _label, key in CIRCUIT_MODEL_CHOICES]
    assert keys == list(CIRCUIT_MODELS)
    assert set(CIRCUIT_MODELS) == {"R(RC)", "R(RQ)", "R(RQ)(RQ)", "R(RQ)W"}
    assert keys[0] == "R(RC)" and DEFAULT_MODEL_KEY == "R(RC)"
    assert set(WEIGHTINGS) == {"uniform", "modulus", "proportional"}


def test_all_weightings_and_robust_loss_are_accepted():
    f = np.logspace(4, -1, 40)
    z = _r_rq(f) * (1.0 + 0.002 * np.sin(np.arange(len(f))))

    fits = [fit_circuit(f, z, "R(RQ)", weighting=name) for name in WEIGHTINGS]
    for name, result in zip(WEIGHTINGS, fits):
        assert result.weighting == name
        assert np.isfinite(result.chi2) and result.chi2 >= 0.0
        assert np.isfinite(result.r2)

    robust = fit_circuit(f, z, "R(RQ)", loss="soft_l1")
    assert robust.success is True
    assert np.isfinite(robust.r2)


def test_fit_validation_and_cleanup_of_invalid_points():
    with pytest.raises(ValueError):
        fit_circuit([1, 2, 3], [1 + 0j, 2 + 0j], "R(RQ)")       # 形状不一致
    with pytest.raises(ValueError):
        fit_circuit([1, 2], [1 + 0j, 2 + 0j], "R(RQ)")          # 点数不足
    with pytest.raises(ValueError):
        fit_circuit([1, 2, 3], [1 + 0j, 2 + 0j, 3 + 0j], "R(RQ)(RQ)")  # 自由度不足
    with pytest.raises(ValueError):
        fit_circuit([1, 2, 3, 4], [1 + 0j] * 4, "NoSuchModel")
    with pytest.raises(ValueError):
        fit_circuit([1, 2, 3, 4], [1 + 0j] * 4, "R(RQ)", weighting="bogus")

    f = np.logspace(4, -1, 30)
    z = _r_rq(f)
    # 清理非正频率与含 NaN 的点后，仍应能用剩余点拟合
    f_bad = np.concatenate([[0.0, -1.0, np.nan], f])
    z_bad = np.concatenate([[1 + 1j, 2 + 0j, 1 + 0j], z])
    result = fit_circuit(f_bad, z_bad, "R(RQ)")
    assert len(result.freq) == len(f)
    assert result.params["Rs"] == pytest.approx(10.0, rel=1e-3)


def test_export_fit_curve_writes_measured_fitted_and_residuals(tmp_workdir):
    f = np.logspace(4, -2, 30)
    z = _r_rq(f)
    result = fit_circuit(f, z, "R(RQ)")
    path = tmp_workdir / "fit.csv"

    written = export_fit_curve(result, path)

    assert written == str(path)
    frame = pd.read_csv(path)
    assert list(frame.columns) == [
        "Freq_Hz", "Zre_exp_Ohm", "Zim_exp_Ohm", "Zre_fit_Ohm", "Zim_fit_Ohm",
        "Residual_Re_Ohm", "Residual_Im_Ohm"]
    assert len(frame) == len(f)
    assert np.max(np.abs(frame["Residual_Re_Ohm"])) < 1e-4


# ---------------------------------------------------------------- 拟合界面
def test_module_reads_headerless_five_column_cs_format(qapp, tmp_workdir):
    """Cs 数据为无表头 5 列：频率、实部、虚部、|Z|、相位；取前三列即可拟合。"""
    from modules.circuit_fit import ModCircuitFit

    f = np.logspace(5, -2, 60)
    z = _r_rc(f)
    path = tmp_workdir / "EIS-n-29.csv"
    path.write_text("\n".join(
        f"{fi:.6e}, {zi.real:.6e}, {zi.imag:.6e}, {abs(zi):.6e}, "
        f"{np.degrees(np.angle(zi)):.1f}"
        for fi, zi in zip(f, z)) + "\n", encoding="utf-8")
    module = ModCircuitFit()
    logs = []
    module.log_ready.connect(logs.append)

    assert module.load_file(str(path)) is True
    assert len(module.freq) == len(f)
    assert any("按前三列" in line for line in logs), logs
    assert module._run_fit() is True
    result = module.fit_result
    assert result.model_key == "R(RC)"
    for name, expected in (("Rs", 4.8), ("Rct", 150.0), ("Cdl", 2.0e-4)):
        assert result.params[name] == pytest.approx(expected, rel=1e-3)
    assert result.r2 == pytest.approx(1.0, abs=1e-6)


def test_module_loads_data_and_runs_fit(qapp, tmp_workdir):
    from modules.circuit_fit import ModCircuitFit

    f = np.logspace(5, -2, 45)
    z = _r_rq(f)
    path = _write_eis_csv(tmp_workdir / "EIS-p-1.csv", f, z)
    module = ModCircuitFit()
    logs = []
    module.log_ready.connect(logs.append)
    assert module.dd_model.currentData() == "R(RC)", "图示 Rs+(Rct∥Cdl) 应是默认电路"

    assert module.load_file(str(path)) is True
    assert module.freq is not None and len(module.freq) == len(f)
    assert module.btn_fit.isEnabled() is True
    assert module.btn_export_fit.isEnabled() is False
    assert module.plot_panel.freq is not None
    assert any("已加载 EIS 数据" in line for line in logs)

    # 默认的图示 RC 模型：3 个参数 + f0，无 CPE Q
    assert module._run_fit() is True
    assert module.fit_result.model_key == "R(RC)"
    assert module.table_params.rowCount() == 4
    assert module.table_params.item(3, 0).text().startswith("f0")
    assert not any("CPE Q" in module.table_params.item(row, 0).text()
                   for row in range(module.table_params.rowCount()))

    module.dd_model.setCurrentIndex(module.dd_model.findData("R(RQ)"))
    assert module._run_fit() is True
    result = module.fit_result
    assert result is not None and result.model_key == "R(RQ)"
    assert result.params["Rct"] == pytest.approx(150.0, rel=1e-3)
    assert module.table_params.rowCount() == 6          # 4 参数 + f0 + Q
    names = [module.table_params.item(row, 0).text()
             for row in range(module.table_params.rowCount())]
    assert {"Rs", "Rct", "tau", "alpha"} <= set(names)
    assert any("f0" in name for name in names) and any("CPE Q" in name for name in names)
    assert "R2" in module.lbl_metrics.text()
    assert module.btn_export_fit.isEnabled() is True
    assert any("拟合完成" in line for line in logs)


def test_module_plot_views_render_after_fit(qapp, tmp_workdir):
    from modules.circuit_fit import ModCircuitFit

    f = np.logspace(5, -2, 45)
    path = _write_eis_csv(tmp_workdir / "EIS-p-1.csv", f, _r_rq(f))
    module = ModCircuitFit()
    module.load_file(str(path))
    module.dd_model.setCurrentIndex(module.dd_model.findData("R(RQ)"))
    module._run_fit()
    panel = module.plot_panel

    panel.dd_view.setCurrentIndex(panel.dd_view.findData("bode"))
    panel.render()
    assert len(panel.fig.axes) == 2
    assert panel.fig.axes[0].get_title().startswith("EIS Bode")
    assert len(panel.fig.axes[0].get_lines()) >= 2   # measured + fit

    panel.dd_view.setCurrentIndex(panel.dd_view.findData("residuals"))
    panel.render()
    assert len(panel.fig.axes) == 1
    assert len(panel.fig.axes[0].get_lines()) >= 3   # Re + Im + zero line
    assert "Residual" in panel.fig.axes[0].get_ylabel()

    panel.dd_view.setCurrentIndex(panel.dd_view.findData("nyquist"))
    panel.render()
    assert len(panel.fig.axes) == 1
    assert len(panel.fig.axes[0].get_lines()) >= 2


def test_module_clears_stale_fit_when_model_or_options_change(qapp, tmp_workdir):
    from modules.circuit_fit import ModCircuitFit

    f = np.logspace(5, -2, 45)
    path = _write_eis_csv(tmp_workdir / "EIS-p-1.csv", f, _r_rq(f))
    module = ModCircuitFit()
    module.load_file(str(path))
    module.dd_model.setCurrentIndex(module.dd_model.findData("R(RQ)"))
    module._run_fit()
    assert module.fit_result is not None

    module.dd_model.setCurrentIndex(module.dd_model.findData("R(RQ)W"))

    assert module.fit_result is None, "换电路模型后旧拟合必须失效"
    assert module.table_params.rowCount() == 0
    assert module.btn_export_fit.isEnabled() is False
    assert module.plot_panel.result is None

    module._run_fit()
    assert module.fit_result is not None
    module.dd_weighting.setCurrentIndex(module.dd_weighting.findData("uniform"))
    assert module.fit_result is None, "换加权方式后旧拟合必须失效"
    module._run_fit()
    assert module.fit_result is not None
    module.cb_robust.setChecked(True)
    assert module.fit_result is None, "切换稳健损失后旧拟合必须失效"


def test_module_rejects_bad_files_and_fit_without_data(qapp, tmp_workdir, no_blocking_dialogs):
    from modules.circuit_fit import ModCircuitFit

    bad = tmp_workdir / "garbage.csv"
    bad.write_text("not an EIS file\n", encoding="utf-8")
    module = ModCircuitFit()
    logs = []
    module.log_ready.connect(logs.append)

    assert module.load_file(str(bad)) is False
    assert module.freq is None
    assert module.btn_fit.isEnabled() is False
    assert any("读取失败" in line for line in logs)

    assert module._run_fit() is False
    assert no_blocking_dialogs, "运行前无数据时应弹提示（已替换为记录器）"


def test_module_exports_fit_csv(qapp, tmp_workdir, monkeypatch):
    import modules.circuit_fit as cf_ui
    from modules.circuit_fit import ModCircuitFit

    f = np.logspace(5, -2, 35)
    path = _write_eis_csv(tmp_workdir / "EIS-p-1.csv", f, _r_rq(f))
    target = tmp_workdir / "exported_fit.csv"
    monkeypatch.setattr(cf_ui.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *args, **kwargs: (str(target), "")))
    module = ModCircuitFit()
    module.load_file(str(path))
    module.dd_model.setCurrentIndex(module.dd_model.findData("R(RQ)"))
    module._run_fit()

    module._handle_export()

    assert target.exists()
    frame = pd.read_csv(target)
    assert len(frame) == len(f)
    assert "Zre_fit_Ohm" in frame.columns
