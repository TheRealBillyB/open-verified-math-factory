from __future__ import annotations

import io
import json
import math
import random
import time
from pathlib import Path
from xml.etree import ElementTree

import pytest
from PIL import Image

from mathfactory import (
    render_diagram,
    render_diagram_png,
    render_diagram_svg,
    supported_diagram_task_types,
    supports_diagram,
)
from mathfactory.diagrams import _scene_for
from mathfactory.diagrams import (
    render_diagram_png as module_png,
)
from mathfactory.diagrams import (
    render_diagram_svg as module_svg,
)
from mathfactory.presets import diagram_generator_ids
from mathfactory.registry import create_generator

EXPECTED_TASK_TYPES = {
    "triangle_double_area",
    "convex_hull_double_area",
    "circle_geometry",
    "lattice_polytope",
    "reflection_isometry",
    "random_walk_stationary",
    "msc05_graph_spanning_paths",
    "turan_graph",
    "network_flow",
    "finite_automaton",
    "divisibility_lattice",
    "finite_lattice",
    "interval_union_measure",
    "interval_topology",
    "step_density_probability",
    "linear_program_triangle",
    "plane_curve_tangent",
    "curve_intersection",
    "quadrature_error",
    "composite_conduction",
    "channel_flow_profile",
    "elliptic_finite_difference",
    "ftcs_heat",
    "inverse_channel_flow",
    "inverse_composite_conduction",
}


def test_public_api_and_task_type_coverage() -> None:
    assert set(supported_diagram_task_types()) >= EXPECTED_TASK_TYPES
    assert render_diagram_svg is module_svg
    assert render_diagram_png is module_png
    assert supports_diagram({"task_type": "triangle_area", "inputs": {}})
    assert supports_diagram({"task_type": "linear_program", "inputs": {}})
    assert not supports_diagram({"task_type": "unknown_task", "inputs": {}})
    with pytest.raises(ValueError, match="format"):
        render_diagram({"task_type": "triangle_area", "inputs": {}}, fmt="gif")


@pytest.mark.parametrize("difficulty", (1, 5, 10))
@pytest.mark.parametrize("generator_id", diagram_generator_ids())
def test_every_supported_renderer_is_deterministic(
    generator_id: str,
    difficulty: int,
) -> None:
    generator = create_generator(generator_id)
    problem = generator.generate(
        random.Random(10_000 + difficulty),
        difficulty,
    )
    spec = problem.problem_spec
    assert spec is not None
    assert supports_diagram(spec)
    svg_first = render_diagram_svg(spec)
    svg_second = render_diagram_svg(spec)
    png_first = render_diagram_png(spec)
    png_second = render_diagram_png(spec)
    assert svg_first == svg_second
    assert png_first == png_second
    assert png_first.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_first == render_diagram(spec, fmt="png")
    assert svg_first == render_diagram(spec, fmt="svg")
    root = ElementTree.fromstring(svg_first)
    assert root.tag.endswith("svg")
    assert root.attrib["viewBox"] == "0 0 720 540"
    image = Image.open(io.BytesIO(png_first))
    image.verify()


def test_png_rendering_is_fast_enough_for_bulk_use() -> None:
    generator = create_generator("msc51_triangle_area_v1")
    spec = generator.generate(random.Random(5), 3).problem_spec
    started = time.perf_counter()
    for _ in range(30):
        render_diagram_png(spec)
    elapsed = time.perf_counter() - started
    assert elapsed / 30 < 0.05


def test_diagram_renderers_do_not_mutate_spec() -> None:
    generator = create_generator("msc90_linear_program_v1")
    spec = generator.generate(random.Random(11), 3).problem_spec
    before = json.dumps(spec, sort_keys=True)
    render_diagram_svg(spec)
    render_diagram_png(spec)
    assert json.dumps(spec, sort_keys=True) == before


def test_anti_spoiler_schematics_omit_answers() -> None:
    lp = create_generator("msc90_linear_program_v1").generate(random.Random(12), 4)
    lp_svg = render_diagram_svg(lp.problem_spec).lower()
    assert "optimal" not in lp_svg
    assert "max_flow" not in lp_svg

    flow = create_generator("msc90_network_flow_v1").generate(random.Random(13), 4)
    flow_svg = render_diagram_svg(flow.problem_spec).lower()
    assert "max_flow" not in flow_svg
    assert "min_cut" not in flow_svg
    assert "flow_edges" not in flow_svg

    tangent = create_generator("msc14_plane_curve_tangent_v1").generate(
        random.Random(14),
        4,
    )
    tangent_svg = render_diagram_svg(tangent.problem_spec).lower()
    assert "slope" not in tangent_svg
    assert "intercept" not in tangent_svg
    assert "tangent" not in tangent_svg

    turan = create_generator("msc05_turan_graph_v1").generate(random.Random(15), 4)
    turan_svg = render_diagram_svg(turan.problem_spec).lower()
    for forbidden in ("part_sizes", "edge_count", "clique", "chromatic"):
        assert forbidden not in turan_svg

    conduction = create_generator("msc80_composite_conduction_v1").generate(
        random.Random(16),
        4,
    )
    conduction_svg = render_diagram_svg(conduction.problem_spec).lower()
    assert "flux" not in conduction_svg
    assert "interface_temperatures" not in conduction_svg

    channel = create_generator("msc76_channel_flow_profile_v1").generate(
        random.Random(17),
        4,
    )
    channel_svg = render_diagram_svg(channel.problem_spec).lower()
    assert "profile" not in channel_svg


def test_network_flow_reciprocal_edges_are_split_and_colored() -> None:
    spec = {
        "task_type": "network_flow",
        "inputs": {
            "n": 2,
            "source": 0,
            "sink": 1,
            "edges": [[0, 1, 14], [1, 0, 4]],
        },
    }
    scene = _scene_for(spec)
    edge_lines = [element for element in scene if element[0] == "line"]
    assert len(edge_lines) == 2
    first = edge_lines[0][1]
    second = edge_lines[1][1]
    assert round(first[0], 3) != round(second[0], 3)
    assert min(first[0], second[0]) < 360 < max(first[0], second[0])
    capacities = [
        element for element in scene if element[0] == "text" and element[1][2] in {"14", "4"}
    ]
    assert len(capacities) == 2
    assert {element[1][2] for element in capacities} == {"14", "4"}
    assert len({round(element[1][0], 3) for element in capacities}) == 2
    ring_colors = {
        element[2]["stroke"] for element in scene if element[0] == "circle" and element[1][2] == 23
    }
    assert ring_colors == {"#059669", "#dc2626"}


def test_linear_program_label_is_offset_with_white_halo() -> None:
    spec = {
        "task_type": "linear_program_triangle",
        "inputs": {"a": 1, "b": 1, "c": 10, "p": 3, "q": 2},
    }
    scene = _scene_for(spec)
    label = next(
        element for element in scene if element[0] == "text" and element[1][2] == "1x + 1y = 10"
    )
    red_line = next(
        element
        for element in scene
        if element[0] == "line" and element[2].get("color") == "#dc2626"
    )
    x0, y0, x1, y1 = red_line[1]
    lx, ly = label[1][:2]
    distance = abs((x1 - x0) * (y0 - ly) - (x0 - lx) * (y1 - y0))
    distance /= math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
    assert distance > 15
    halos = [
        element
        for element in scene
        if element[0] == "rect"
        and element[2].get("fill") == "#ffffff"
        and element[1][0] <= lx <= element[1][0] + element[1][2]
        and element[1][1] <= ly <= element[1][1] + element[1][3]
    ]
    assert halos


def test_renderer_source_has_no_eval_or_sympify() -> None:
    source = Path("src/mathfactory/diagrams.py").read_text(encoding="utf-8")
    assert "eval(" not in source
    assert "sp.sympify" not in source
