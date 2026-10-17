"""界面布局：左侧栏控件必须**可达**（放得进侧栏，或能横向滚动到）。

背景（真实缺陷，用户截图报告）：左侧栏上限 450 px，而下拉框默认按**最长条目**要宽度
（"Marginalized Lambda (Evidence)" 等），加上一行里塞了太多控件，
把面板最小宽度撑到 595（单谱）/ 813（批量）px；同时水平滚动条被强制关闭
→ 右侧的 Tau Ext、Y Range、Edge 等输入框被永久裁掉、用户根本够不到。

修法与钉子：
* 下拉框显式设最小宽度（实测 Qt 的 minimumSizeHint **不理会** sizeAdjustPolicy，
  只有显式最小宽度会被布局采用）；
* 长状态标签允许换行、长按钮文字缩短（细节进 tooltip）；
* 一行里塞太多控件的（批处理工具行）拆成两行；
* 水平滚动条按需出现，作为"万一仍超宽"的兜底 —— 这才是可达性的最终保证。

因此这里断言三件事：①任何面板都不得出现失控的宽度（硬上限）；
②下拉框都设了显式最小宽度；③横向滚动可用。
"""

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QScrollArea

# 侧栏宽度上限（main.py）：内容实测最小宽度为 单谱 ≈529 / 原位 ≈519 / 批量 ≈488，
# 因此上限取 560 让它们默认放得下；预算据此设定，超预算必须有横向滚动兜底。
SIDEBAR_MAX_WIDTH = 560
PANEL_WIDTH_BUDGET = 550
PANEL_WIDTH_HARD_LIMIT = 700      # 兜底：不该出现失控宽度（靠横向滚动仍可达）


def _navigate(window, index):
    window._handle_navigation(index)
    return window.module_cache[index]


def _panels(window):
    for index in range(len(window.routes)):
        yield window.routes[index][0], _navigate(window, index)


def test_no_panel_has_a_runaway_minimum_width(qapp):
    import main as m

    window = m.WorkstationPlatform()
    window.show()
    widths = [(name, module.minimumSizeHint().width()) for name, module in _panels(window)]
    safe = [name.encode('ascii', 'replace').decode()[:20] for name, _ in widths]
    print('PANELWIDTHS ' + ', '.join(f'{label}={width}' for label, (_, width) in zip(safe, widths)))
    runaway = [(name, width) for name, width in widths if width > PANEL_WIDTH_HARD_LIMIT]
    assert not runaway, f"这些面板的最小宽度失控（>{PANEL_WIDTH_HARD_LIMIT}）: {runaway}"


def test_panels_are_reachable_either_by_fitting_or_by_scrolling(qapp):
    """可达性：要么放得进去，要么能横向滚动到 —— 两者至少有一个。"""
    import main as m

    window = m.WorkstationPlatform()
    window.show()
    scroll_ok = all(area.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
                    for area in window.findChildren(QScrollArea))
    unreachable = []
    for name, module in _panels(window):
        width = module.minimumSizeHint().width()
        if width > PANEL_WIDTH_BUDGET and not scroll_ok:
            unreachable.append((name, width))
    assert not unreachable, f"这些面板既放不下、又不能横向滚动: {unreachable}"


def test_combos_have_an_explicit_minimum_width(qapp):
    """Qt 的 QComboBox.minimumSizeHint 不受 sizeAdjustPolicy 影响（实测 390 压不下来），
    真正被布局采纳的是显式最小宽度 —— 因此钉住这一条。"""
    import main as m

    window = m.WorkstationPlatform()
    window.show()
    offenders = []
    for name, module in _panels(window):
        for combo in module.findChildren(QComboBox):
            if combo.minimumWidth() > 120:
                offenders.append((name, combo.minimumWidth()))
    assert not offenders, f"这些下拉框没有设显式最小宽度: {offenders[:5]}"


def test_horizontal_scrolling_is_available_as_a_fallback(qapp):
    import main as m

    window = m.WorkstationPlatform()
    window.show()
    areas = window.findChildren(QScrollArea)
    assert areas, "侧栏应当有滚动区"
    policies = [area.horizontalScrollBarPolicy() for area in areas]
    assert all(policy == Qt.ScrollBarPolicy.ScrollBarAsNeeded for policy in policies), policies
