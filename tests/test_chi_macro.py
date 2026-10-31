"""T2.7：CHI 宏生成的校验。

原实现的三个问题：
1. `nV = max(El, min(Eh, V_lst[k]))` 之后写 `eh: nV / el: El`——目标电压被剪到 El 时
   会出现 `eh == el`，而 CHI 要求 `eh > el`，生成的是无效宏；
2. 目标电压不可达时 `find_crossings` 一律夹到区间端点，于是几十个 CP 步挤在同一个电压上，
   而不是提示用户；
3. Ic/Ia 默认为 0，会静默生成 `ic: 0` 的充放电指令。
"""

import numpy as np
import pytest
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from modules.chi_macro import ModChiMacro


def _gcd(n=200, v_min=2.0, v_max=4.0):
    x = np.linspace(0.0, 100.0, n)
    y = np.concatenate([
        np.linspace(v_min, v_max, n // 2),
        np.linspace(v_max, v_min, n - n // 2),
    ])
    return x, y


def _params(**overrides):
    params = {
        "mode": 2,
        "n_points": 11,
        "Ic": 0.0001,
        "Ia": 0.0001,
        "Eh": 4.0,
        "El": 2.0,
        "fh": 1e5,
        "fl": 0.01,
        "align_start": True,
        "folder": "C:/Data/EIS",
        "amp": 0.005,
        "qt": 2,
        "delay": 10,
        "Tc": 86400.0,
        "Ta": 86400.0,
        "si": 0.1,
        "cl": 1,
    }
    params.update(overrides)
    return params


def _prepare(mod, params):
    mod.gcd_x, mod.gcd_y = _gcd()
    mod.adv_params = {k: params[k] for k in ("folder", "amp", "qt", "delay", "Tc", "Ta", "si", "cl")}
    mod.mode_combo.setCurrentIndex(params["mode"] - 1)
    mod.pts_spin.setValue(params["n_points"])
    mod.ic_spin.setValue(params["Ic"])
    mod.ia_spin.setValue(params["Ia"])
    mod.eh_spin.setValue(params["Eh"])
    mod.el_spin.setValue(params["El"])
    mod.fh_spin.setValue(params["fh"])
    mod.fl_spin.setValue(params["fl"])
    mod.chk_align.setChecked(params["align_start"])
    return mod._get_params_dict()


# ------------------------------------------------------------------ 参数校验
@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"Ic": 0.0}, "充电电流"),
        ({"Ia": 0.0}, "放电电流"),
        ({"Eh": 2.0, "El": 3.0}, "上限电压"),
        ({"Eh": 3.0, "El": 3.0}, "上限电压"),
        ({"fh": 1.0, "fl": 100.0}, "高频"),
        ({"si": 0.0}, "采样间隔"),
        ({"cl": 0}, "循环"),
        ({"Tc": 0.0}, "充电超时"),
        ({"folder": ""}, "输出目录"),
    ],
)
def test_invalid_parameters_are_reported(qapp, overrides, fragment):
    mod = ModChiMacro()
    params = _ready_params(mod, overrides)
    problems = mod.validate_plan(params, *_gcd())

    assert any(fragment in problem for problem in problems), f"未报告 {fragment}: {problems}"


def _ready_params(mod, overrides):
    params = _params(**overrides)
    _prepare(mod, params)
    return mod._get_params_dict()


def test_valid_parameters_produce_no_problems(qapp):
    mod = ModChiMacro()
    params = _ready_params(mod, {})
    assert mod.validate_plan(params, *_gcd()) == []


def test_tiny_data_sets_do_not_crash_validation_or_preview(qapp):
    """点数极少的垃圾文件也不能让校验/预览越界崩溃。"""
    mod = ModChiMacro()
    params = _ready_params(mod, {})
    tiny_x, tiny_y = np.array([0.0, 1.0]), np.array([3.0, 3.5])

    problems = mod.validate_plan(params, tiny_x, tiny_y)
    assert isinstance(problems, list), problems

    mod.gcd_x, mod.gcd_y = tiny_x, tiny_y
    mod._update_preview()  # 不应抛异常


# ------------------------------------------------------------- 目标电压可达性
def test_unreachable_target_voltages_are_reported(qapp):
    """要求从 2.0~4.0 V 取样，但数据只到 3.0 V：必须报错而不是把点全夹到端点。"""
    mod = ModChiMacro()
    params = _ready_params(mod, {"Eh": 4.0, "El": 2.0})
    x, y = _gcd(v_min=2.0, v_max=3.0)

    problems = mod.validate_plan(params, x, y)
    assert any("可达" in problem or "不可达" in problem for problem in problems), problems


def test_reachable_targets_pass(qapp):
    mod = ModChiMacro()
    params = _ready_params(mod, {"Eh": 4.0, "El": 2.0})
    assert mod.validate_plan(params, *_gcd(v_min=1.8, v_max=4.2)) == []


def _gcd_with_segment_edges():
    """模拟真实 GCD：充电段从 2.019 V 起步、放电段只到 3.989 V，但**总量程**是 2.000~4.000。

    这正是用户 D:\\MobaXterm\\pba\\GCD.txt 的形态：
    * 充电段 2.0189 ~ 4.0000
    * 放电段 2.0000 ~ 3.9891
    旧实现按"分段范围"判定，于是 2.000 与 4.000 都被判不可达（误报）。
    """
    n = 200
    x = np.linspace(0.0, 100.0, n)
    charge = np.linspace(2.0189, 4.0000, n // 2)
    discharge = np.linspace(4.0000, 2.0000, n - n // 2)
    discharge[-1] = 2.0000
    discharge[1] = 3.9891          # 让放电段最高点略低于 4.000
    return x, np.concatenate([charge, discharge])


def test_targets_are_judged_against_the_whole_measured_window(qapp):
    """回归：目标电压是**绝对电位**，应看整段 GCD 的量程，而不是充/放各自的范围。"""
    mod = ModChiMacro()
    params = _ready_params(mod, {"Eh": 4.0, "El": 2.0})

    problems = mod.validate_plan(params, *_gcd_with_segment_edges())

    # 不应出现"不可达"的抱怨（其余参数都合法）
    assert not any("不可达" in problem for problem in problems), problems


def test_targets_outside_the_measured_window_are_still_reported(qapp):
    mod = ModChiMacro()
    params = _ready_params(mod, {"Eh": 4.2, "El": 1.9})
    x, y = _gcd_with_segment_edges()

    problems = mod.validate_plan(params, x, y)

    assert any("不可达" in problem for problem in problems), problems


def test_unreachable_message_includes_the_measured_range(qapp):
    """报错要给出实测范围，用户才知道该填什么。"""
    mod = ModChiMacro()
    params = _ready_params(mod, {"Eh": 4.0, "El": 2.0})
    x, y = _gcd(v_min=2.0, v_max=3.0)

    problems = mod.validate_plan(params, x, y)
    message = next(problem for problem in problems if "不可达" in problem)

    assert "实测电位范围" in message
    assert "2.000" in message and "3.000" in message


# --------------------------------------------------- 弛豫容差（用户要求放宽）
def test_relaxation_tolerance_accepts_a_small_inset(qapp):
    """充/放电转入 EIS 前电位会弛豫，实测端点内缩几十 mV 属正常 —— 应放行。"""
    from modules.chi_macro import _UNREACHABLE_TOLERANCE_V

    assert _UNREACHABLE_TOLERANCE_V == pytest.approx(0.05), "容差应为 50 mV"

    mod = ModChiMacro()
    params = _ready_params(mod, {"Eh": 4.0, "El": 2.0})
    x, _ = _gcd()
    inset = np.concatenate([
        np.linspace(2.030, 3.970, 100),
        np.linspace(3.970, 2.030, 100),
    ])

    problems = mod.validate_plan(params, x, inset)

    assert not any("不可达" in problem for problem in problems), problems


def test_relaxation_tolerance_still_rejects_a_large_inset(qapp):
    mod = ModChiMacro()
    params = _ready_params(mod, {"Eh": 4.0, "El": 2.0})
    x, _ = _gcd()
    inset = np.concatenate([
        np.linspace(2.080, 3.920, 100),
        np.linspace(3.920, 2.080, 100),
    ])

    problems = mod.validate_plan(params, x, inset)

    assert any("不可达" in problem for problem in problems), problems


def test_endpoint_deviation_reports_how_far_the_data_falls_short(qapp):
    from modules.chi_macro import _endpoint_deviation

    params = {"Eh": 4.0, "El": 2.0}
    # 两端都比预设内缩 30 mV
    y = np.concatenate([np.linspace(2.030, 3.970, 50), np.linspace(3.970, 2.030, 50)])

    dev_low, dev_high = _endpoint_deviation(params, y)

    assert dev_low == pytest.approx(0.030, abs=1e-9)
    assert dev_high == pytest.approx(0.030, abs=1e-9)


def test_targets_stay_exactly_at_the_preset_limits(qapp, tmp_workdir, monkeypatch,
                                                   no_blocking_dialogs):
    """关键语义：**目标电压严格用预设 Eh/El**，不会吸附到实测的 2.03/3.97。"""
    import re

    mod = ModChiMacro()
    _ready_params(mod, {"Eh": 4.0, "El": 2.0})
    # 实测端点比预设内缩 30 mV（模拟弛豫）
    mod.gcd_x, mod.gcd_y = _gcd()
    mod.gcd_y = np.concatenate([
        np.linspace(2.030, 3.970, 100),
        np.linspace(3.970, 2.030, 100),
    ])
    target = tmp_workdir / "preset_limits.mcr"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))

    mod._export_macro()

    assert target.exists(), "在弛豫容差内应当能导出"
    text = target.read_text(encoding="utf-8")
    eh_values = [float(v) for v in re.findall(r"^eh:\s*([\d.]+)", text, re.MULTILINE)]
    el_values = [float(v) for v in re.findall(r"^el:\s*([\d.]+)", text, re.MULTILINE)]
    assert max(eh_values) == pytest.approx(4.0), f"上限应严格是预设 4.0，实际 {max(eh_values)}"
    assert min(el_values) == pytest.approx(2.0), f"下限应严格是预设 2.0，实际 {min(el_values)}"


# ------------------------------------------------------------------ 导出行为
def test_export_is_blocked_when_validation_fails(qapp, tmp_workdir, monkeypatch, no_blocking_dialogs):
    mod = ModChiMacro()
    params = _ready_params(mod, {"Ic": 0.0})
    target = tmp_workdir / "blocked.mcr"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))

    mod._export_macro()

    assert not target.exists(), "参数非法时仍然写出了宏文件"
    assert any(kind == "critical" for kind, _ in no_blocking_dialogs), no_blocking_dialogs


def test_exported_macro_has_strict_eh_greater_than_el(qapp, tmp_workdir, monkeypatch, no_blocking_dialogs):
    mod = ModChiMacro()
    _ready_params(mod, {})
    target = tmp_workdir / "valid.mcr"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))

    mod._export_macro()
    assert target.exists(), "合法参数未能导出宏"

    problems = _audit_macro_text(target.read_text(encoding="utf-8"))
    assert not problems, f"生成的宏含无效指令: {problems}"


def test_exported_macro_uses_positive_currents(qapp, tmp_workdir, monkeypatch, no_blocking_dialogs):
    mod = ModChiMacro()
    _ready_params(mod, {})
    target = tmp_workdir / "currents.mcr"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))

    mod._export_macro()
    text = target.read_text(encoding="utf-8")

    for line in text.splitlines():
        if line.startswith("ic:") or line.startswith("ia:"):
            value = float(line.split(":", 1)[1].strip())
            assert value > 0, f"宏里出现了非正电流: {line}"


def _audit_macro_text(text):
    """逐块检查：每个 CP 块的 eh 必须严格大于 el。"""
    problems = []
    block = {}
    block_index = 0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        if line == "":
            continue
        if line.startswith(("tech:", "ic:", "ia:", "eh:", "el:", "tc:", "ta:", "pn:", "si:", "cl:", "fh:", "fl:", "amp:", "qt:")):
            key, _, value = line.partition(":")
            block[key] = value.strip()
        if line == "run":
            block_index += 1
            if block.get("tech") == "cp":
                eh, el = block.get("eh"), block.get("el")
                if eh is not None and el is not None and float(eh) <= float(el):
                    problems.append(f"第 {block_index} 个 CP 块 eh={eh} <= el={el}")
            block = {}
    return problems


# ------------------------------------------------ 等电压目标点：含端点的等间隔网格
def test_voltage_grid_includes_both_limits_with_even_spacing(qapp):
    """用户要求：El=2、Eh=4、点数 21 → 2.0, 2.2, 2.4, …, 4.0（步长 0.2）。

    21 点 = 每侧 11 个（2.0~4.0 步长 0.2），其中 4.0 由充/放共享。
    """
    mod = ModChiMacro()
    x = np.arange(1000, dtype=float)
    y = np.concatenate([np.linspace(2.0, 4.0, 500), np.linspace(4.0, 2.0, 500)])
    mod.gcd_x, mod.gcd_y = x, y

    _x1, charge, _x2, discharge = mod._calculate_sampling_points(
        {"El": 2.0, "Eh": 4.0, "n_points": 21, "mode": 2})

    assert [round(float(v), 2) for v in charge] == [
        2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0]
    assert [round(float(v), 2) for v in discharge] == [
        3.8, 3.6, 3.4, 3.2, 3.0, 2.8, 2.6, 2.4, 2.2, 2.0]
    # 21 是**总测点数**（充电 11 + 放电 10，4.0 由两段共享）；
    # 电压网格则是 11 个值：2.0, 2.2, …, 4.0（步长 0.2）。
    assert len(charge) + len(discharge) == 21
    unique = sorted({round(float(v), 2) for v in np.concatenate([charge, discharge])})
    assert unique == [2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0], unique


def test_boundary_voltage_still_gets_an_eis_point(qapp, tmp_workdir, monkeypatch,
                                                  no_blocking_dialogs):
    """端点 2.0 V 在充电方向无法构成 CP 步（eh 必须 > el），但**必须**保留 EIS。"""
    mod = ModChiMacro()
    _ready_params(mod, {"Eh": 4.0, "El": 2.0, "n_points": 21})
    mod.gcd_x = np.arange(1000, dtype=float)
    mod.gcd_y = np.concatenate([np.linspace(2.0, 4.0, 500), np.linspace(4.0, 2.0, 500)])
    target = tmp_workdir / "boundary.mcr"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))

    mod._export_macro()

    text = target.read_text(encoding="utf-8")
    assert "Boundary EIS at 2.000 V" in text, "边界电位应保留 EIS 测量"
    assert not _audit_macro_text(text), "边界 EIS 不应引入 eh<=el 的无效指令"


# ------------------------------------------------ 目标文件被占用 / 只读
def test_write_error_message_tells_the_user_what_to_do():
    from modules.chi_macro import describe_write_error

    text = describe_write_error("D:/MobaXterm/pba/chi_macro.txt",
                                PermissionError(13, "Permission denied"))

    assert "D:/MobaXterm/pba/chi_macro.txt" in text
    assert "关闭" in text, "应提示关闭正在占用它的程序"
    assert "只读" in text
    assert "杀毒" in text
    assert "另存" in text


def test_locked_target_offers_save_as_and_writes_elsewhere(qapp, tmp_workdir,
                                                           monkeypatch,
                                                           no_blocking_dialogs):
    """模拟 Linux 上不可能、Windows 上很常见的一步：目标被占用 -> 另存为。"""
    from modules import chi_macro as chi

    mod = ModChiMacro()
    _ready_params(mod, {"Eh": 4.0, "El": 2.0, "n_points": 21})
    mod.gcd_x = np.arange(1000, dtype=float)
    mod.gcd_y = np.concatenate([np.linspace(2.0, 4.0, 500), np.linspace(4.0, 2.0, 500)])

    locked = tmp_workdir / "chi_macro.txt"
    alt = tmp_workdir / "chi_macro_alt.mcr"

    calls = {"save_as": 0, "question": 0}

    def fake_get_save(parent, caption, directory, filters):
        calls["save_as"] += 1
        return (str(locked), "") if calls["save_as"] == 1 else (str(alt), "")

    def fake_question(*args, **kwargs):
        calls["question"] += 1
        return QMessageBox.StandardButton.Yes

    real_generate = mod.generate_macro

    def flaky_generate(x, y, path, params):
        if str(path) == str(locked):
            raise PermissionError(13, "Permission denied", str(locked))
        return real_generate(x, y, path, params)

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_get_save))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(fake_question))
    monkeypatch.setattr(mod, "generate_macro", flaky_generate)

    mod._export_macro()

    assert calls["question"] == 1, "应询问是否另存"
    assert alt.exists(), "另存路径应被写出"
    assert "tech: imp" in alt.read_text(encoding="utf-8")


def test_locked_target_can_be_abandoned(qapp, tmp_workdir, monkeypatch,
                                        no_blocking_dialogs):
    """用户选择"否"时不写任何文件，也不抛异常。"""
    mod = ModChiMacro()
    _ready_params(mod, {"Eh": 4.0, "El": 2.0, "n_points": 21})
    mod.gcd_x = np.arange(1000, dtype=float)
    mod.gcd_y = np.concatenate([np.linspace(2.0, 4.0, 500), np.linspace(4.0, 2.0, 500)])
    locked = tmp_workdir / "locked.txt"

    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(locked), "")))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
    monkeypatch.setattr(mod, "generate_macro",
                        lambda *a, **k: (_ for _ in ()).throw(
                            PermissionError(13, "Permission denied")))

    mod._export_macro()          # 不应抛出
    assert not locked.exists()
