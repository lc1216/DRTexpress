"""两组控件合并成弹窗 + 三个控制台问题的回归测试（先写测试，此时应当失败）。"""

import logging
import warnings

import numpy as np
import pytest

# ============================================================ 控制台问题


def test_trim_group_does_not_add_the_same_layout_twice(qapp):
    """QLayout::addChildLayout: layout already has a parent —— 同一个布局被加了两次。

    注意：重复 addLayout 时 Qt 会把该布局**转移**父级，所以从项表上看不出重复；
    必须直接捕获 Qt 自己打印的这条消息。
    """
    from PyQt6.QtCore import QtMsgType, qInstallMessageHandler

    from modules.components import ControlPanel

    messages = []

    def collector(mode, context, message):
        messages.append((mode, message))

    previous = qInstallMessageHandler(collector)
    try:
        ControlPanel()
    finally:
        qInstallMessageHandler(previous)

    offenders = [msg for mode, msg in messages if "already has a parent" in msg]
    assert not offenders, offenders


def test_tiny_negative_values_are_clipped_without_logging(caplog):
    """求解器容差内的微小负值（~1e-8）不应刷日志。"""
    from core import math_engine

    if hasattr(math_engine, "_WARNED_NON_NEGATIVE"):
        math_engine._WARNED_NON_NEGATIVE = False

    with caplog.at_level(logging.WARNING):
        clipped = math_engine._clip_non_negative(np.array([1.0, -4.09e-08, 2.0, -1.7e-07]))

    assert np.all(clipped >= 0.0)
    assert not caplog.records, [record.getMessage() for record in caplog.records]


def test_significant_negative_logs_only_once(caplog):
    """显著负值要告警，但每个进程只报一次（否则批量 100 条就是 100 行）。"""
    from core import math_engine

    if hasattr(math_engine, "_WARNED_NON_NEGATIVE"):
        math_engine._WARNED_NON_NEGATIVE = False

    with caplog.at_level(logging.WARNING):
        math_engine._clip_non_negative(np.array([1.0, -0.05]))
        math_engine._clip_non_negative(np.array([1.0, -0.05]))

    assert len(caplog.records) == 1, [record.getMessage() for record in caplog.records]


def test_flw_kernel_does_not_overflow_at_high_frequency():
    """tanh(s)/s 在 |Re s| 很大时溢出（RuntimeWarning: overflow encountered in tanh）。"""
    from core.math_engine import build_A_matrix

    omega = 2.0 * np.pi * np.logspace(7, 0, 40)
    tau_vec = np.logspace(-6, 3, 60)
    d_ln_tau = float(np.mean(np.diff(np.log(tau_vec))))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        A_re, A_im, n_base, scales = build_A_matrix(
            omega, tau_vec, d_ln_tau, False, False, use_diff=True, tau_diff=1e-2
        )

    overflow = [w for w in caught if "overflow" in str(w.message) or "tanh" in str(w.message)]
    assert not overflow, [str(w.message) for w in overflow]
    assert np.all(np.isfinite(A_re)) and np.all(np.isfinite(A_im))


def test_flw_kernel_matches_the_analytic_limit_for_large_s():
    """大 |s| 时必须退化为 1/s（tanh(s)→1），小 |s| 时为 1−s²/3。"""
    from core.math_engine import build_A_matrix

    tau_diff = 1e-2
    tau_vec = np.logspace(-6, 3, 20)
    d_ln_tau = float(np.mean(np.diff(np.log(tau_vec))))

    omega = np.array([2.0 * np.pi * 1e7])
    A_re, A_im, n_base, _ = build_A_matrix(
        omega, tau_vec, d_ln_tau, False, False, use_diff=True, tau_diff=tau_diff
    )
    column = n_base - 1                      # 扩散基底的列（最后一个基底列）
    built = A_re[0, column] + 1j * A_im[0, column]
    s = np.sqrt(1j * omega[0] * tau_diff)
    assert built == pytest.approx(complex(1.0 / s), rel=1e-6)

    omega_small = np.array([2.0 * np.pi * 1e-9])
    A_re2, A_im2, n_base2, _ = build_A_matrix(
        omega_small, tau_vec, d_ln_tau, False, False, use_diff=True, tau_diff=tau_diff
    )
    built2 = A_re2[0, n_base2 - 1] + 1j * A_im2[0, n_base2 - 1]
    s2 = np.sqrt(1j * omega_small[0] * tau_diff)
    assert built2 == pytest.approx(complex(1.0 - s2 ** 2 / 3.0), rel=1e-4)


# ============================================================ 两组控件合并


def test_fit_elements_widgets_are_merged_into_one_button(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()

    assert hasattr(panel, "btn_fit_elements"), "三个元件开关应当合并成一个按钮"
    # 原始控件仍然存在（get_config/apply_config 依赖它们）
    for name in ("cb_L0", "cb_C0", "cb_diff"):
        assert hasattr(panel, name), name
    # 但它们已经在弹窗里，而不是直接摆在左栏
    for name in ("cb_L0", "cb_C0", "cb_diff"):
        widget = getattr(panel, name)
        assert widget.window() is not panel, f"{name} 应当放在弹窗里"


def test_axes_settings_are_merged_into_one_button(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()

    assert hasattr(panel, "btn_axes"), "坐标轴范围应当合并成一个按钮"
    for name in ("cb_manual_axis", "spin_x_min", "spin_x_max", "spin_y_min", "spin_y_max"):
        assert hasattr(panel, name), name
    assert panel.spin_x_min.window() is not panel


def test_fit_button_text_summarises_the_selection(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()
    assert "none" in panel.btn_fit_elements.text().lower()

    panel.cb_L0.setChecked(True)
    panel.cb_diff.setChecked(True)

    text = panel.btn_fit_elements.text()
    assert "L0" in text and "FLW" in text, text

    panel.cb_L0.setChecked(False)
    panel.cb_diff.setChecked(False)
    assert "none" in panel.btn_fit_elements.text().lower()


def test_axes_button_text_follows_the_manual_switch(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()
    assert "auto" in panel.btn_axes.text().lower()

    panel.cb_manual_axis.setChecked(True)
    panel.spin_x_min.setValue(-6.0)
    panel.spin_x_max.setValue(3.0)
    panel.spin_y_min.setValue(0.0)
    panel.spin_y_max.setValue(80.0)

    text = panel.btn_axes.text()
    assert "-6" in text and "3" in text and "80" in text, text


def test_moved_controls_still_drive_the_config_and_axis_config(qapp):
    """控件搬家后，get_config / get_axis_config / apply_config 必须照旧工作。"""
    from core.config import DRTConfig
    from modules.components import ControlPanel

    panel = ControlPanel()

    panel.cb_L0.setChecked(True)
    assert panel.get_config().use_L0 is True

    panel.cb_manual_axis.setChecked(True)
    axis = panel.get_axis_config()
    assert axis["enabled"] is True
    assert axis["x_min"] == pytest.approx(-5.0)
    assert axis["y_max"] == pytest.approx(50.0)

    panel.apply_config(DRTConfig(use_diff=True))
    assert panel.cb_diff.isChecked() is True
    assert panel.get_config().use_diff is True


def test_qp_solve_does_not_emit_third_party_deprecation_noise():
    """每解一次都刷两行 osqp 的 PendingDeprecationWarning，也属于控制台噪声。"""
    from core.math_engine import solve_nonneg_qp

    A = np.eye(6)
    b = np.ones(6)
    penalty = np.eye(6)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solve_nonneg_qp(A, b, penalty, 1e-6, 0)

    noise = [str(item.message) for item in caught if "raise_error" in str(item.message)]
    assert not noise, noise


@pytest.mark.slow
def test_axis_labels_and_titles_stay_inside_the_canvas(qapp):
    """纵轴标签/标题被画布边缘裁掉过一次（固定 left=0.08 装不下 Capacitance (F)）。"""
    from core.models import DRTDataState
    from modules.components import PlotPanel

    f = np.logspace(5, -1.1, 60)
    w = 2.0 * np.pi * f
    z = 4.5 + 1.0 / (1.0 / 55 + 1j * w * 2e-5) + 1.0 / (1j * w * 1.1e-4)
    state = DRTDataState()
    state.freq = f
    state.Z_exp = z
    state.tau_vec = np.logspace(-6, 2, 80)
    state.gamma = np.exp(-0.5 * ((np.log(state.tau_vec) + 3.0) / 0.5) ** 2)

    panel = PlotPanel()
    panel.resize(1000, 760)
    panel.show()

    views = [panel.dd_view.itemText(i) for i in range(panel.dd_view.count())]
    offenders = []
    for view in views:
        panel.update_plot(state, view)
        panel.canvas.draw()
        ylabel = panel.ax.yaxis.label.get_window_extent()
        if view in ("Nyquist Plot (EIS Data)",):
            continue          # 该视图的纵轴是 -Z''，标签同样适用，但数据太窄时不画
        if ylabel.x0 < 0:
            offenders.append((view, round(float(ylabel.x0), 2)))
        title = panel.ax.title.get_window_extent()
        if title.width > 0 and (title.x0 < 0 or title.x1 > panel.canvas.width()):
            offenders.append((view + " (title)", round(float(title.x0), 2)))
    assert not offenders, offenders


def test_trim_range_is_merged_into_one_button(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()

    assert hasattr(panel, "btn_trim_range"), "频段裁剪应当合并成一个按钮"
    for name in ("spin_f_min", "spin_f_max", "btn_apply_trim"):
        assert hasattr(panel, name), name
        assert getattr(panel, name).window() is not panel, f"{name} 应当在弹窗里"
    assert "0.01" in panel.btn_trim_range.text(), panel.btn_trim_range.text()


def test_trim_button_text_follows_the_values(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()
    panel.spin_f_min.setValue(0.5)
    panel.spin_f_max.setValue(20000.0)

    text = panel.btn_trim_range.text()
    assert "0.5" in text and "20000" in text, text


def test_trim_apply_still_emits_the_signal_and_closes_the_dialog(qapp):
    """最重要的行为不能变：Apply 仍发 trim_requested(f_min, f_max)（drt_single 依赖它）。"""
    from modules.components import ControlPanel

    panel = ControlPanel()
    panel.spin_f_min.setValue(1.25)
    panel.spin_f_max.setValue(4321.0)
    received = []
    panel.trim_requested.connect(lambda lo, hi: received.append((lo, hi)))

    panel.btn_apply_trim.click()

    assert received == [(1.25, 4321.0)], received


def test_trim_button_text_follows_apply_config(qapp):
    from core.config import DRTConfig
    from modules.components import ControlPanel

    panel = ControlPanel()
    panel.apply_config(DRTConfig(f_min=0.25, f_max=5e4))

    text = panel.btn_trim_range.text()
    assert "0.25" in text and "50000" in text, text


def test_peak_settings_are_merged_into_one_button(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()

    assert hasattr(panel, "btn_peak_settings"), "峰解卷积参数应当合并成一个按钮"
    params = ("dd_peak_mode", "spin_peaks", "dd_peak_model", "dd_peak_count",
              "dd_noise_model", "spin_huber_k", "dd_preset", "btn_save_preset")
    for name in params:
        widget = getattr(panel, name)
        assert widget.window() is not panel, f"{name} 应当在弹窗里"
    # 动作按钮（Run Peak Fit）必须留在面板上，不能一起藏进弹窗
    assert panel.btn_run_peak.window() is panel, "Run Peak Fit 应当留在面板上"


def test_peak_button_text_summarises_the_settings(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()
    text = panel.btn_peak_settings.text()
    assert "3 peaks" in text and "Pseudo-Voigt" in text, text

    panel.spin_peaks.setValue(5)
    panel.dd_peak_model.setCurrentText(list(panel.dd_peak_model.itemText(i)
                                            for i in range(panel.dd_peak_model.count()))[1])
    updated = panel.btn_peak_settings.text()
    assert "5 peaks" in updated, updated


def test_peak_settings_still_drive_the_config(qapp):
    from modules.components import ControlPanel

    panel = ControlPanel()
    panel.dd_peak_model.setCurrentText("ZARC (Cole-Cole)")
    panel.dd_peak_count.setCurrentText("Auto (BIC)")
    panel.spin_peaks.setValue(7)

    config = panel.get_config()

    assert config.peak_model == "ZARC (Cole-Cole)"
    assert config.peak_n_selection == "Auto (BIC)"
    # 峰数是跑峰拟合时的运行时参数（不进配置），直接验控件值
    assert panel.spin_peaks.value() == 7


def test_manual_init_still_toggles_the_num_peaks_row(qapp):
    """搬到弹窗后，Manual Init 仍应隐藏 Num Peaks、显示 Init Taus。"""
    from modules.components import ControlPanel

    panel = ControlPanel()
    panel.dd_peak_mode.setCurrentText("Manual Init")

    assert panel.spin_peaks.isHidden() is True
    assert panel.lbl_peak_num.isHidden() is True
    assert panel.edit_manual_tau.isHidden() is False

    panel.dd_peak_mode.setCurrentText("Auto Find")
    assert panel.spin_peaks.isHidden() is False
