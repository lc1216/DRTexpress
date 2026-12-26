# src/modules/circuit_builder.py
"""等效电路原理图控件与自定义电路（串/并联）设置对话框。

* `CircuitSchematicView`：用 core.circuit_schematic 的 PNG 绘制原理图，可用于拟合页预览。
* `CircuitBuilderDialog`：从预设或当前候选载入电路，在树上选择串联组 / 并联组，
  按所选元件类型（R/C/L/CPE(Q)/W/Ws/Wo）添加元件、新建并联支路、删除，右侧实时刷新
  电路原理图与符号公式；接受后返回一个标准 circuit_dsl 节点，可直接用 fit_network 拟合。

对话框内部用 `_DraftGroup` 保存“草稿树”，因此刚新建、只有一个元件的并联支路也能保留
待编辑（DSL 的 Parallel 至少需要两个支路；草稿转换回 DSL 时会自动折叠单子节点组）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QGroupBox, QHBoxLayout, QLabel,
    QPushButton, QSizePolicy, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from core.circuit_dsl import (
    C, L, Q, R, W, Wo, Ws, Element, Parallel, Series, parallel, series,
)
from core.circuit_schematic import circuit_schematic_png
from core.circuit_search import default_seed_circuits

_LOGGER = logging.getLogger(__name__)


class CircuitSchematicView(QWidget):
    """显示当前电路的原理图；QPixmap 由 PNG 字节加载，空状态显示提示文字。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.circuit = None
        self._pixmap = QPixmap()
        self.setMinimumHeight(100)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setToolTip("等效电路原理图（元件上方标参数名 tag）")

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API 名称
        if not self._pixmap.isNull() and self._pixmap.width() > 0:
            # 高而窄的 R∥C 图需要更多高度才能看清；宽链图则保持较矮。
            wanted_height = round(700.0 * self._pixmap.height() / self._pixmap.width())
            return QSize(640, max(120, min(260, wanted_height)))
        return QSize(640, 150)

    def has_pixmap(self) -> bool:
        return not self._pixmap.isNull()

    def set_circuit(self, circuit) -> None:
        """设置要绘制的 CircuitNode（None 清空）。绘制失败只记录日志、显示空状态。"""
        self.circuit = circuit
        self._pixmap = QPixmap()
        if circuit is not None:
            try:
                png = circuit_schematic_png(circuit, dpi=150)
                if not self._pixmap.loadFromData(png, "PNG"):
                    raise ValueError("QPixmap 无法解码电路图 PNG")
                self.setToolTip(circuit.formula)
            except Exception as exc:          # noqa: BLE001 - 图失败不应中断拟合
                _LOGGER.warning("电路原理图绘制失败: %s", exc)
                self._pixmap = QPixmap()
        else:
            self.setToolTip("等效电路原理图（元件上方标参数名 tag）")
        self.updateGeometry()
        self.update()

    def paintEvent(self, _event):        # noqa: N802 - Qt API 名称
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        if self._pixmap.isNull():
            painter.setPen(QColor("#6B7280"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Circuit diagram appears here.")
        else:
            target = self.rect().adjusted(6, 4, -6, -4)
            if target.width() > 0 and target.height() > 0:
                scaled = self._pixmap.scaled(
                    target.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                x = target.x() + (target.width() - scaled.width()) // 2
                y = target.y() + (target.height() - scaled.height()) // 2
                painter.drawPixmap(x, y, scaled)
        painter.setPen(QColor("#D1D5DB"))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))


@dataclass
class _DraftGroup:
    """编辑器草稿组：允许 1 个子节点，用于正在搭建的并联支路。"""

    kind: str                   # "S" = 串联组， "P" = 并联组
    children: List[Union[Element, "_DraftGroup"]]


def _to_draft(node) -> Union[Element, _DraftGroup]:
    if isinstance(node, Element):
        return node
    if isinstance(node, Series):
        return _DraftGroup("S", [_to_draft(child) for child in node.children])
    if isinstance(node, Parallel):
        return _DraftGroup("P", [_to_draft(child) for child in node.children])
    raise TypeError(f"不支持的电路节点: {type(node).__name__}")


def _root_draft(circuit) -> _DraftGroup:
    """顶层始终是串联组；若原电路是单个 Parallel/Element，包一层单子串联组。"""
    if isinstance(circuit, Series):
        draft = _to_draft(circuit)
        assert isinstance(draft, _DraftGroup)
        return draft
    return _DraftGroup("S", [_to_draft(circuit)])


def _draft_to_circuit(node) -> Union[Element, Series, Parallel]:
    if isinstance(node, Element):
        return node
    children = [_draft_to_circuit(child) for child in node.children]
    if not children:
        raise ValueError("电路为空：至少需要一个元件")
    if node.kind == "S":
        return series(*children)
    return parallel(*children)


def _draft_at_path(root, path: Sequence[int]):
    node = root
    for index in path:
        if not isinstance(node, _DraftGroup) or index < 0 or index >= len(node.children):
            return None
        node = node.children[index]
    return node


def _draft_element_count(node) -> int:
    if isinstance(node, Element):
        return 1
    return sum(_draft_element_count(child) for child in node.children)


def _prune_empty_draft_groups(node):
    if isinstance(node, Element):
        return node
    kept = []
    for child in node.children:
        pruned = _prune_empty_draft_groups(child)
        if pruned is not None:
            kept.append(pruned)
    node.children = kept
    return node if kept else None


def _fresh_element(circuit, kind: str) -> Element:
    """为所选元件类型选一个与当前电路参数名不冲突的自动 tag。"""
    used = {spec.name for spec in circuit.params}
    factories = {"R": R, "C": C, "L": L, "Q": Q, "W": W, "Ws": Ws, "Wo": Wo}
    prefix = {"R": "R", "C": "C", "L": "L", "Q": "Q", "W": "W",
              "Ws": "D", "Wo": "D"}[kind]
    factory = factories[kind]
    for number in range(1, 10000):
        tag = f"{prefix}{number}"
        element = factory(tag)
        names = {spec.name for spec in element.params}
        if not (names & used):
            return element
    raise ValueError("找不到可用的元件 tag")          # pragma: no cover


def _draft_label(node) -> str:
    if isinstance(node, _DraftGroup):
        return "Series (串联组)" if node.kind == "S" else "Parallel (并联组)"
    type_labels = {
        "R": "电阻 R", "C": "电容 C", "L": "电感 L", "Q": "CPE",
        "W": "Warburg W", "Ws": "有限长度扩散 Ws", "Wo": "有限空间扩散 Wo",
    }
    return f"{node.formula}   [{type_labels.get(node.kind, node.kind)}]"


class CircuitBuilderDialog(QDialog):
    """自定义串并联电路的设置控件；`circuit()` 返回编辑结果。"""

    def __init__(self, parent=None, circuit=None):
        super().__init__(parent)
        self.setWindowTitle("Custom Circuit Builder — 设置等效电路")
        self.resize(1040, 650)
        self.setMinimumSize(820, 560)
        if circuit is None:
            circuit = default_seed_circuits()[0]
        self._root = _root_draft(circuit)
        self._initial_circuit = circuit
        self._items_by_path = {}
        self._build_ui()
        self._load_circuit(circuit)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        outer = QVBoxLayout(self)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("<b>Preset template:</b>"))
        self.dd_preset = QComboBox()
        self.dd_preset.addItem("— Load a seed-circuit preset —", None)
        for index, seed in enumerate(default_seed_circuits()):
            self.dd_preset.addItem(f"Seed {index + 1} · {seed.formula}", index)
        self.dd_preset.setToolTip("载入一个预设作为起点，然后继续增删元件 / 并联支路")
        self.dd_preset.activated.connect(self._on_preset_activated)
        preset_row.addWidget(self.dd_preset, 1)
        outer.addLayout(preset_row)

        hint = QLabel(
            "在左侧树上选择 Series/Parallel 组后添加元件；如果选中元件，则加入它的父组。"
            "“New parallel branch”会在顶层串联组新建一个并联支路，随后选中该 Parallel 组继续 "
            "Add element 即可在同一支路添加第二个元件。所有参数名自动避免重复。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #4B5563;")
        outer.addWidget(hint)

        body = QHBoxLayout()
        left = QVBoxLayout()
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Circuit structure（选择组以添加元件）"])
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setMinimumHeight(230)
        self.tree.itemSelectionChanged.connect(self._on_selection_changed)
        left.addWidget(self.tree, 1)

        kind_row = QHBoxLayout()
        kind_row.addWidget(QLabel("<b>Element type:</b>"))
        self.dd_kind = QComboBox()
        self.dd_kind.addItem("R — 电阻 (Ω)", "R")
        self.dd_kind.addItem("C — 理想电容 (F)", "C")
        self.dd_kind.addItem("L — 电感 (H)", "L")
        self.dd_kind.addItem("Q — CPE 常相位角元件", "Q")
        self.dd_kind.addItem("W — 半无限 Warburg", "W")
        self.dd_kind.addItem("Ws — 有限长度扩散", "Ws")
        self.dd_kind.addItem("Wo — 有限空间扩散", "Wo")
        kind_row.addWidget(self.dd_kind, 1)
        left.addLayout(kind_row)

        controls = QHBoxLayout()
        self.btn_add = QPushButton("＋ Add element")
        self.btn_add.setToolTip("把所选类型的元件加到当前选中的 Series/Parallel 组")
        self.btn_add.clicked.connect(self._add_element)
        controls.addWidget(self.btn_add)
        self.btn_new_branch = QPushButton("＋ New parallel branch")
        self.btn_new_branch.setToolTip("在顶层串联组新增一个并联支路（先包含所选元件）")
        self.btn_new_branch.clicked.connect(self._add_parallel_branch)
        controls.addWidget(self.btn_new_branch)
        self.btn_remove = QPushButton("🗑 Remove selected")
        self.btn_remove.setEnabled(False)
        self.btn_remove.clicked.connect(self._remove_selected)
        controls.addWidget(self.btn_remove)
        left.addLayout(controls)

        self.lbl_selection = QLabel("")
        self.lbl_selection.setWordWrap(True)
        self.lbl_selection.setStyleSheet("color: #4B5563;")
        left.addWidget(self.lbl_selection)

        right_box = QGroupBox("Circuit diagram preview")
        rb = QVBoxLayout(right_box)
        self.schematic_view = CircuitSchematicView()
        self.schematic_view.setMinimumHeight(300)
        rb.addWidget(self.schematic_view, 1)
        self.lbl_formula = QLabel("")
        self.lbl_formula.setWordWrap(True)
        self.lbl_formula.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        rb.addWidget(self.lbl_formula)
        right = QVBoxLayout()
        right.addWidget(right_box, 1)

        body.addLayout(left, 1)
        body.addLayout(right, 1)
        outer.addLayout(body, 1)

        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #1E3A8A;")
        outer.addWidget(self.lbl_status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        buttons.addWidget(self.btn_cancel)
        self.btn_accept = QPushButton("✅ Use Circuit && Fit")
        self.btn_accept.setDefault(True)
        self.btn_accept.clicked.connect(self.accept)
        buttons.addWidget(self.btn_accept)
        outer.addLayout(buttons)

    # ------------------------------------------------------------------ 编辑
    def circuit(self):
        """当前草稿转成标准 CircuitNode；单个待建并联支路会折叠为其唯一元件。"""
        return _draft_to_circuit(self._root)

    def _selected_path(self) -> Tuple[int, ...]:
        item = self.tree.currentItem()
        if item is None:
            return ()
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data is None:
            return ()
        return tuple(int(value) for value in data)

    def _select_path(self, path: Sequence[int]) -> bool:
        item = self._items_by_path.get(tuple(path))
        if item is None:
            return False
        self.tree.setCurrentItem(item)
        return True

    def _rebuild_tree(self, select_path: Sequence[int] = ()):
        self.tree.blockSignals(True)
        self.tree.clear()
        self._items_by_path = {}
        root_item = QTreeWidgetItem([_draft_label(self._root)])
        root_item.setData(0, Qt.ItemDataRole.UserRole, [])
        self.tree.addTopLevelItem(root_item)
        self._items_by_path[()] = root_item
        self._populate_tree(root_item, self._root, ())
        self.tree.expandAll()
        self.tree.blockSignals(False)
        if not self._select_path(select_path):
            self._select_path(())
        self._on_selection_changed()

    def _populate_tree(self, parent_item, node, parent_path):
        if not isinstance(node, _DraftGroup):
            return
        for index, child in enumerate(node.children):
            path = parent_path + (index,)
            item = QTreeWidgetItem([_draft_label(child)])
            item.setData(0, Qt.ItemDataRole.UserRole, list(path))
            parent_item.addChild(item)
            self._items_by_path[path] = item
            self._populate_tree(item, child, path)

    def _update_preview(self):
        circuit = self.circuit()
        self.schematic_view.set_circuit(circuit)
        self.lbl_formula.setText(
            f"<b>Formula:</b> {circuit.formula}<br>"
            f"<span style='color:#6B7280;'>canonical: {circuit.canonical} · "
            f"{len(circuit.params)} 个参数</span>"
        )

    def _set_status(self, text: str):
        self.lbl_status.setText(text)

    def _load_circuit(self, circuit):
        self._root = _root_draft(circuit)
        self._rebuild_tree(())
        self._update_preview()
        self.lbl_status.setText(
            "选择左侧树中的组/元件，用上方控件添加或删除；右侧原理图会实时更新。"
        )
        for index in range(1, self.dd_preset.count()):
            seed = default_seed_circuits()[self.dd_preset.itemData(index)]
            if seed.canonical == circuit.canonical:
                self.dd_preset.blockSignals(True)
                self.dd_preset.setCurrentIndex(index)
                self.dd_preset.blockSignals(False)
                break
        else:
            self.dd_preset.blockSignals(True)
            self.dd_preset.setCurrentIndex(0)
            self.dd_preset.blockSignals(False)

    def _on_preset_activated(self, index: int):
        preset_index = self.dd_preset.itemData(index)
        if preset_index is None:
            return
        seed = default_seed_circuits()[preset_index]
        self._load_circuit(seed)
        self._set_status(f"已载入预设 {preset_index + 1}: {seed.formula}")

    def _on_selection_changed(self):
        path = self._selected_path()
        node = _draft_at_path(self._root, path)
        self.btn_remove.setEnabled(bool(path) and node is not None)
        if isinstance(node, _DraftGroup):
            text = ("当前选中串联组：Add element 会追加到该组的串联链。"
                    if node.kind == "S"
                    else "当前选中并联组：Add element 会向同一并联支路再添加一个元件。")
        elif isinstance(node, Element):
            text = (f"当前选中元件 {node.formula}：Add element 会把新元件加到它的父组；"
                    "也可改选父组再添加。")
        else:
            text = "选择左侧的串联组、并联组或元件。"
        self.lbl_selection.setText(text)

    def _target_group_for_add(self):
        """返回 (path, group)；选择元件时加入其父组，选择根时加入根组。"""
        path = self._selected_path()
        node = _draft_at_path(self._root, path)
        if isinstance(node, _DraftGroup):
            return path, node
        if path:
            parent_path = path[:-1]
            parent = _draft_at_path(self._root, parent_path)
            if isinstance(parent, _DraftGroup):
                return parent_path, parent
        return None

    def _add_element(self):
        target = self._target_group_for_add()
        if target is None:
            self._set_status("请先在左侧树中选择一个串联/并联组（或其中的元件）。")
            return
        target_path, group = target
        kind = str(self.dd_kind.currentData())
        element = _fresh_element(self.circuit(), kind)
        group.children.append(element)
        self._rebuild_tree(target_path)
        self._update_preview()
        self._set_status(f"已添加 {element.formula} 到所选组。")

    def _add_parallel_branch(self):
        kind = str(self.dd_kind.currentData())
        element = _fresh_element(self.circuit(), kind)
        self._root.children.append(_DraftGroup("P", [element]))
        branch_path = (len(self._root.children) - 1,)
        self._rebuild_tree(branch_path)
        self._update_preview()
        self._set_status(
            f"已在顶层新建并联支路（初始元件 {element.formula}）。"
            "保持选中该 Parallel 组，再 Add element 添加第二个元件，就形成真正的并联支路。"
        )

    def _remove_selected(self):
        path = self._selected_path()
        if not path:
            self._set_status("根串联组不能删除；请选择要删除的元件或子组。")
            return
        parent = _draft_at_path(self._root, path[:-1])
        if not isinstance(parent, _DraftGroup) or path[-1] >= len(parent.children):
            return
        if _draft_element_count(self._root) <= 1:
            self._set_status("至少保留一个元件。")
            return
        removed_index = path[-1]
        removed = parent.children.pop(removed_index)
        _prune_empty_draft_groups(self._root)
        self._rebuild_tree(path[:-1])
        self._update_preview()
        self._set_status(f"已删除 {removed.formula if isinstance(removed, Element) else '子电路组'}。")
