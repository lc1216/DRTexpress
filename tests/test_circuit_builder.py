"""自定义电路设置控件：增删元件、并联支路、预设、名称去重与接入 fit_network。"""

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog

import modules.circuit_fit as cf_ui
from core.circuit_dsl import (
    C, R, Element, Parallel, Series, parallel, series,
)
from core.circuit_search import default_seed_circuits
from modules.circuit_builder import CircuitBuilderDialog

FREQUENCY = np.logspace(5, -2, 35)


def _elements(node):
    if isinstance(node, Element):
        return [node]
    return [element for child in node.children for element in _elements(child)]


def _groups(node):
    if isinstance(node, Element):
        return []
    return [node] + [group for child in node.children for group in _groups(child)]


def _write_eis(path, freq, z):
    rows = ["Freq,Zre,Zim"] + [
        f"{f:.12g},{zi.real:.12g},{zi.imag:.12g}" for f, zi in zip(freq, z)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _find_draft_path(node, predicate, path=()):
    if predicate(node):
        return path
    children = getattr(node, "children", [])
    for index, child in enumerate(children):
        found = _find_draft_path(child, predicate, path + (index,))
        if found is not None:
            return found
    return None


def test_builder_adds_elements_parallel_branch_and_removes(qapp):
    seed = series(R("Rs"), parallel(R("Rct"), C("Cdl")))
    dialog = CircuitBuilderDialog(circuit=seed)
    try:
        assert dialog.circuit().formula == seed.formula
        assert dialog.schematic_view.has_pixmap() is True
        initial_params = len(dialog.circuit().params)

        dialog._select_path(())
        dialog.dd_kind.setCurrentIndex(dialog.dd_kind.findData("Q"))
        dialog._add_element()
        circuit = dialog.circuit()
        assert any(element.kind == "Q" and element.tag == "Q1"
                   for element in _elements(circuit))
        assert len(circuit.params) == initial_params + 2
        assert dialog.schematic_view.has_pixmap() is True

        # 再添加同类型元件时自动用 Q2 / alpha2，不跟已有参数名冲突。
        dialog._select_path(())
        dialog._add_element()
        q_tags = {element.tag for element in _elements(dialog.circuit())
                  if element.kind == "Q"}
        assert {"Q1", "Q2"} <= q_tags

        # 新建只含一个元件的并联支路：草稿保留该组，方便继续 Add element。
        dialog._select_path(())
        dialog.dd_kind.setCurrentIndex(dialog.dd_kind.findData("W"))
        dialog._add_parallel_branch()
        branch_path = dialog._selected_path()
        assert branch_path
        assert "Parallel" in dialog.tree.currentItem().text(0)
        # 在选中的并联组里再加一个 Wo，形成真正的 W ∥ Wo 支路。
        dialog.dd_kind.setCurrentIndex(dialog.dd_kind.findData("Wo"))
        dialog._add_element()
        circuit = dialog.circuit()
        assert any(isinstance(group, Parallel)
                   and {"W", "Wo"} <= {child.kind for child in group.children}
                   for group in _groups(circuit))
        assert any(element.kind == "Wo" for element in _elements(circuit))

        # 删除刚加入的 Wo；保留 W 的单个子组在转换回 DSL 时会折叠。
        wo_path = _find_draft_path(
            dialog._root, lambda node: isinstance(node, Element) and node.kind == "Wo")
        assert wo_path is not None
        before = len(dialog.circuit().params)
        dialog._select_path(wo_path)
        dialog._remove_selected()
        assert not any(element.kind == "Wo" for element in _elements(dialog.circuit()))
        assert len(dialog.circuit().params) < before

        # 根串联组不能删除。
        dialog._select_path(())
        before_formula = dialog.circuit().formula
        dialog._remove_selected()
        assert dialog.circuit().formula == before_formula

        # 载入预设：种子 8 为 L0 + R(RQ)。
        preset_index = next(
            index for index in range(1, dialog.dd_preset.count())
            if dialog.dd_preset.itemData(index) == 7)
        dialog._on_preset_activated(preset_index)
        preset = default_seed_circuits()[7]
        assert dialog.circuit().structure == preset.structure
        assert "L0" in dialog.circuit().formula
    finally:
        dialog.close()


def test_custom_circuit_builder_button_uses_fit_network(qapp, tmp_workdir, monkeypatch):
    custom = series(R("Rx"), parallel(R("Ry"), C("Cy")))
    mapping = {"Rx": 10.0, "Ry": 150.0, "Cy": 2e-4}
    z = custom.evaluate([mapping[spec.name] for spec in custom.params], FREQUENCY)
    path = _write_eis(tmp_workdir / "EIS-custom.csv", FREQUENCY, z)

    module = cf_ui.ModCircuitFit()
    try:
        assert module.load_file(str(path)) is True
        seen = {}

        class FakeBuilderDialog:
            def __init__(self, parent, circuit):
                seen["initial"] = circuit

            def exec(self):
                return QDialog.DialogCode.Accepted

            def circuit(self):
                return custom

        monkeypatch.setattr(cf_ui, "CircuitBuilderDialog", FakeBuilderDialog)
        module._open_circuit_builder()
        assert seen["initial"].formula == "(Cdl ∥ Rct) + Rs"
        assert module.dd_model.currentText().startswith("🧩 自定义电路")
        assert isinstance(module.dd_model.currentData(), Series)
        assert module.fit_result is not None
        assert module.fit_result.model_key == custom.formula
        assert module.fit_result.r2 == pytest.approx(1.0, abs=1e-7)
        assert module.fit_result.params["Rx"] == pytest.approx(10.0, rel=1e-4)
        assert module.plot_panel.schematic_view.circuit.formula == custom.formula
        assert module.btn_export_fit.isEnabled() is True

        # 同一自定义电路再次使用时不重复增加下拉框条目。
        count = module.dd_model.count()
        assert module._ensure_custom_model_item(custom) == count - 1
        assert module.dd_model.count() == count
    finally:
        module.shutdown()
