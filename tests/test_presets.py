"""B 组第四项：参数预设。

两个层次：
* `core/presets.py` —— 内置预设 + 用户预设存储（复用既有的配置序列化，不发明新格式）；
* 面板 `apply_config()` —— 把一份配置**写回界面控件**（`get_config()` 的逆操作）。

关键正确性要求：应用预设后，`get_config()` 必须与该预设**一致**，
包括**界面上没有控件**的那些字段（如 `peak_deconv_enabled` / `area_cm2`）——
否则用户选了预设、结果却少了一半参数，很难发现。
"""

import json

import numpy as np
import pytest

from core.config import DRTConfig
from core.presets import Preset, PresetStore, builtin_presets, default_store_path


# ------------------------------------------------------------------ 内置预设
def test_builtin_presets_exist_are_valid_and_described():
    presets = builtin_presets()
    assert len(presets) >= 3, [preset.name for preset in presets]

    names = [preset.name for preset in presets]
    assert len(names) == len(set(names)), "内置预设名字必须唯一"
    for preset in presets:
        assert isinstance(preset, Preset)
        assert preset.builtin is True
        assert preset.description.strip(), preset.name
        assert preset.config.validate() == [], (preset.name, preset.config.validate())


def test_builtin_presets_are_actually_different():
    """预设要有区分度，不能是同一份配置换名字。"""
    signatures = {preset.config.to_text() for preset in builtin_presets()}
    assert len(signatures) == len(builtin_presets())


def test_default_store_path_is_under_the_user_profile():
    path = default_store_path()
    assert path.endswith("presets.json")
    assert "DRTexpress" in path


# --------------------------------------------------------------- 存储读写
def test_save_and_reload_round_trip(tmp_workdir):
    store = PresetStore(tmp_workdir / "presets.json")
    config = DRTConfig(mode="Bayesian DRT", basis_type="Gaussian", density=33,
                       noise_model="Huber (robust)", huber_k=1.1,
                       # 启用分峰必须给峰位初值（配置层刻意校验）
                       peak_deconv_enabled=True, peak_tau_positions=(1e-3,), area_cm2=2.5)

    store.save("我的配置", config, "用于高阻固态体系")
    reloaded = PresetStore(tmp_workdir / "presets.json").get("我的配置")

    assert reloaded.config == config, (reloaded.config, config)
    assert reloaded.description == "用于高阻固态体系"
    assert reloaded.builtin is False


def test_listing_contains_builtins_and_user_presets(tmp_workdir):
    store = PresetStore(tmp_workdir / "presets.json")
    store.save("自定义A", DRTConfig(density=20))

    names = [preset.name for preset in store.list()]
    assert "自定义A" in names
    for builtin in builtin_presets():
        assert builtin.name in names


def test_user_preset_shadows_a_builtin(tmp_workdir):
    store = PresetStore(tmp_workdir / "presets.json")
    builtin = builtin_presets()[0]
    store.save(builtin.name, DRTConfig(density=17), "覆盖内置")

    entries = [preset for preset in store.list() if preset.name == builtin.name]
    assert len(entries) == 1, "同名应只出现一次"
    assert entries[0].builtin is False
    assert entries[0].config.density == 17


def test_unknown_preset_raises_a_clear_error(tmp_workdir):
    store = PresetStore(tmp_workdir / "presets.json")
    with pytest.raises(KeyError) as error:
        store.get("不存在的预设")
    assert "不存在的预设" in str(error.value)


def test_corrupt_store_file_is_ignored_not_fatal(tmp_workdir):
    path = tmp_workdir / "presets.json"
    path.write_text("{ this is not json", encoding="utf-8")

    store = PresetStore(path)
    names = [preset.name for preset in store.list()]

    assert len(names) >= len(builtin_presets()), "坏文件不应让内置预设一起消失"
    assert store.last_error, "应当记录读取失败的原因，便于用户排查"


def test_store_survives_a_preset_written_by_an_older_schema(tmp_workdir):
    path = tmp_workdir / "presets.json"
    path.write_text(json.dumps({
        "老配置": {"description": "旧版本写的", "text": "Schema_Version = 1\n[Core_Parameters]\n"},
    }, ensure_ascii=False), encoding="utf-8")

    store = PresetStore(path)
    names = [preset.name for preset in store.list()]

    assert "老配置" not in names, "无法解析的旧预设应被跳过"
    assert store.last_error
    with pytest.raises(KeyError):
        store.get("老配置")


def test_delete_only_affects_user_presets(tmp_workdir):
    store = PresetStore(tmp_workdir / "presets.json")
    builtin_name = builtin_presets()[0].name
    store.save("待删", DRTConfig())

    assert store.delete(builtin_name) is False, "内置预设不能删"
    assert store.delete("待删") is True
    assert [preset.name for preset in store.list() if preset.name == "待删"] == []
    assert store.delete("待删") is False, "重复删除应返回 False"


# --------------------------------------------------------- 面板应用预设
def test_panel_applies_a_preset_including_non_widget_fields(qapp):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    panel = module.ctrl_panel
    # 用**界面能表达**的组合：贝叶斯模式下界面会强制 framework 为离散（既有产品规则），
    # 那种"表达不出来"的情况由另一条测试专门覆盖。
    preset_config = DRTConfig(mode="Standard DRT", framework="Basis Functions",
                              basis_type="Gaussian", density=41, use_L0=True,
                              use_gcv=False, lam_manual=0.017, noise_model="Huber (robust)",
                              huber_k=1.1, ci_method="Bayesian Covariance",
                              peak_deconv_enabled=True, peak_tau_positions=(1e-3,),
                              area_cm2=2.5)

    panel.apply_config(preset_config)
    applied = panel.get_config()

    # 界面上的字段：逐项一致
    for field in ("mode", "framework", "basis_type", "density", "use_L0", "use_gcv",
                  "lam_manual", "noise_model", "huber_k", "ci_method"):
        assert getattr(applied, field) == getattr(preset_config, field), field
    # 界面上**没有控件**的字段也必须生效（否则用户以为全应用了）
    assert applied.peak_deconv_enabled is True
    assert applied.peak_tau_positions == (1e-3,)
    assert applied.area_cm2 == 2.5
    assert applied.validate() == []
    assert panel._apply_failures == [], panel._apply_failures


def test_panel_keeps_ui_edits_after_applying_a_preset(qapp):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    panel = module.ctrl_panel
    panel.apply_config(DRTConfig(density=30, area_cm2=2.5))

    panel.spin_density.setValue(44)          # 用户随后改了界面

    applied = panel.get_config()
    assert applied.density == 44, "界面上的修改必须优先于预设"
    assert applied.area_cm2 == 2.5, "没有控件的字段仍来自预设"


def test_panel_preset_dropdown_applies_the_selected_preset(qapp):
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    panel = module.ctrl_panel
    names = [panel.dd_preset.itemText(i) for i in range(panel.dd_preset.count())]
    assert builtin_presets()[0].name in names, names

    target = builtin_presets()[0]
    panel.dd_preset.setCurrentText(target.name)

    applied = panel.get_config()
    assert applied.density == target.config.density
    assert applied.framework == target.config.framework


def test_panel_can_save_the_current_settings_as_a_preset(qapp, tmp_workdir, monkeypatch):
    from modules.drt_single import ModDrtSingle

    store = PresetStore(tmp_workdir / "presets.json")
    module = ModDrtSingle()
    panel = module.ctrl_panel
    panel.preset_store = store
    panel.spin_density.setValue(37)
    monkeypatch.setattr(
        "modules.components.QInputDialog.getText",
        staticmethod(lambda *args, **kwargs: ("现场配置", True)),
    )

    panel._save_preset()

    saved = store.get("现场配置")
    assert saved.config.density == 37


# ------------------------------------------------------------------ CLI 接线
def test_cli_lists_presets(capsys):
    import drtcli

    assert drtcli.main(["presets"]) == drtcli.EXIT_OK
    out = capsys.readouterr().out
    for preset in builtin_presets():
        assert preset.name in out


@pytest.mark.slow
def test_cli_invert_accepts_a_preset_name(tmp_workdir, capsys):
    import drtcli

    f = np.logspace(5, -2, 30)
    w = 2.0 * np.pi * f
    Z = 10.0 + 1.0 / (1.0 / 80.0 + 1j * w * 1e-4)
    source = tmp_workdir / "EIS-p-1.csv"
    np.savetxt(source, np.column_stack([f, Z.real, Z.imag]), delimiter=",", fmt="%.17g")
    out_dir = tmp_workdir / "out"

    code = drtcli.main(["invert", "--preset", builtin_presets()[0].name,
                        "--input", str(source), "--output", str(out_dir), "--quiet"])

    assert code == drtcli.EXIT_OK, capsys.readouterr().out
    assert (out_dir / "EIS-p-1_DRT.csv").exists()
    assert (out_dir / "Session_Parameters.txt").exists()


def test_cli_rejects_both_config_and_preset(tmp_workdir, capsys):
    import drtcli

    template = tmp_workdir / "Template.txt"
    DRTConfig().to_file(template)
    source = tmp_workdir / "EIS-p-1.csv"
    source.write_text("1,2,3\n", encoding="utf-8")

    code = drtcli.main(["invert", "--config", str(template), "--preset",
                        builtin_presets()[0].name, "--input", str(source),
                        "--output", str(tmp_workdir / "out")])

    assert code == drtcli.EXIT_FATAL
    assert "--config" in capsys.readouterr().err


def test_cli_rejects_an_unknown_preset_name(tmp_workdir, capsys):
    import drtcli

    source = tmp_workdir / "EIS-p-1.csv"
    source.write_text("1,2,3\n", encoding="utf-8")

    code = drtcli.main(["invert", "--preset", "没有这个预设", "--input", str(source),
                        "--output", str(tmp_workdir / "out")])

    assert code == drtcli.EXIT_FATAL
    assert "预设" in capsys.readouterr().err


def test_panel_reports_settings_it_cannot_represent(qapp):
    """界面表达不出来的设置必须**报告**，而不是让用户以为整套参数都套上了。

    例：贝叶斯模式下框架被强制为"离散"（下拉禁用）—— 预设里写 Basis Functions 无法表达。
    """
    from modules.drt_single import ModDrtSingle

    module = ModDrtSingle()
    panel = module.ctrl_panel
    messages = []
    panel.preset_applied.connect(messages.append)

    panel.apply_config(DRTConfig(mode="Bayesian DRT", framework="Basis Functions"))

    assert panel._apply_failures, "未报告无法表达的设置"
    assert any("framework" in message for message in panel._apply_failures), panel._apply_failures
    assert any("未完全套用" in message for message in messages), messages
    # 界面规则优先：贝叶斯模式下就是离散
    assert panel.get_config().framework == "Discrete Regularization"
