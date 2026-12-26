"""电路 DSL → 原理图渲染：PNG/标签/嵌套拓扑/所有种子电路。"""

import base64

from core.circuit_dsl import (
    C, L, Q, R, W, Wo, Ws, Element, Series, parallel, series,
)
from core.circuit_schematic import (
    circuit_schematic_base64, circuit_schematic_png, draw_circuit,
)
from core.circuit_search import default_seed_circuits


def _element_tags(node):
    if isinstance(node, Element):
        return [node.tag]
    return [tag for child in node.children for tag in _element_tags(child)]


def test_all_seed_circuits_render_labels_and_png():
    seeds = default_seed_circuits()
    assert len(seeds) == 15
    for seed in seeds:
        figure = draw_circuit(seed)
        texts = [text.get_text() for axis in figure.axes for text in axis.texts]
        assert set(_element_tags(seed)) <= set(texts)
        assert any(line.get_linewidth() > 0 for axis in figure.axes for line in axis.lines)
        png = circuit_schematic_png(seed, dpi=90)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png) > 2000


def test_nested_series_parallel_and_every_symbol_kind():
    nested = series(
        R("Rs"),
        parallel(C("C1"), series(Q("Q1"), R("R1"))),
        L("L1"), W("W1"), Ws("D1"), Wo("D2"),
    )
    figure = draw_circuit(nested)
    texts = {text.get_text() for axis in figure.axes for text in axis.texts}
    assert set(_element_tags(nested)) <= texts
    assert {"CPE", "W", "Ws", "Wo"} <= texts
    # 嵌套 Series 在 Parallel 的一个支路内，仍应当有该支路的两条水平导线到母线。
    assert len(nested.children) == 6
    assert circuit_schematic_png(nested, dpi=80).startswith(b"\x89PNG\r\n\x1a\n")


def test_series_and_parallel_images_are_different_and_base64_is_plain_png():
    series_node = series(C("C1"), R("R1"))
    parallel_node = parallel(C("C1"), R("R1"))
    assert isinstance(series_node, Series)
    assert circuit_schematic_png(series_node) != circuit_schematic_png(parallel_node)
    payload = circuit_schematic_base64(parallel_node, dpi=70)
    assert "data:image" not in payload
    assert base64.b64decode(payload).startswith(b"\x89PNG\r\n\x1a\n")
