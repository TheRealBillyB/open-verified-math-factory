"""Deterministic, anti-spoiler textbook diagrams for problem specifications.

The public SVG API is pure Python. PNG rendering lazily uses Pillow and the
same scene primitives, so the two formats are deterministic and visually
consistent. Diagrams intentionally receive only ``problem_spec`` and never a
final answer.
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from typing import Any

WIDTH = 720
HEIGHT = 540
_BACKGROUND = "#ffffff"
_INK = "#172033"
_MUTED = "#5b6472"
_GRID = "#e5e9f0"
_BLUE = "#2563eb"
_LIGHT_BLUE = "#dbeafe"
_RED = "#dc2626"
_GREEN = "#059669"
_AMBER = "#d97706"
_PURPLE = "#7c3aed"
_FONT = "DejaVu Sans, Arial, sans-serif"

# Public task_type aliases are accepted for convenience. Canonical values are
# the task_type strings emitted in generated problem_spec objects.
_TASK_ALIASES = {
    "triangle_area": "triangle_double_area",
    "convex_hull_area": "convex_hull_double_area",
    "graph_spanning_paths": "msc05_graph_spanning_paths",
    "automata_language": "finite_automaton",
    "linear_program": "linear_program_triangle",
    "elliptic_fd": "elliptic_finite_difference",
}

_SUPPORTED_TASK_TYPES = frozenset(
    {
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
)


def supported_diagram_task_types() -> tuple[str, ...]:
    """Return canonical task types with deterministic diagram support."""

    return tuple(sorted(_SUPPORTED_TASK_TYPES))


def supports_diagram(spec: Mapping[str, Any]) -> bool:
    """Return whether ``spec`` has a supported diagram renderer."""

    if not isinstance(spec, Mapping):
        return False
    task_type = spec.get("task_type")
    if not isinstance(task_type, str):
        return False
    canonical = _TASK_ALIASES.get(task_type, task_type)
    return canonical in _SUPPORTED_TASK_TYPES


def _canonical_task(spec: Mapping[str, Any]) -> str:
    task_type = spec.get("task_type")
    if not isinstance(task_type, str):
        raise ValueError("problem_spec must contain a string task_type")
    canonical = _TASK_ALIASES.get(task_type, task_type)
    if canonical not in _SUPPORTED_TASK_TYPES:
        raise ValueError(f"unsupported diagram task_type: {task_type}")
    return canonical


def _inputs(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise ValueError("problem_spec inputs must be an object")
    return inputs


def _fmt(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            return int(numerator) / int(denominator)
        return float(value)
    raise TypeError(f"expected an exact number, got {type(value).__name__}")


def _text(value: Any) -> str:
    return str(value)


def _line(
    elements: list[tuple[Any, ...]],
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = _INK,
    width: float = 1.5,
    dash: str | None = None,
) -> None:
    elements.append(
        (
            "line",
            (float(start[0]), float(start[1]), float(end[0]), float(end[1])),
            {"color": color, "width": width, "dash": dash},
        )
    )


def _polyline(
    elements: list[tuple[Any, ...]],
    points: Sequence[tuple[float, float]],
    *,
    color: str = _INK,
    width: float = 1.5,
    dash: str | None = None,
) -> None:
    if len(points) < 2:
        return
    elements.append(
        (
            "polyline",
            tuple((float(x), float(y)) for x, y in points),
            {"color": color, "width": width, "dash": dash},
        )
    )


def _polygon(
    elements: list[tuple[Any, ...]],
    points: Sequence[tuple[float, float]],
    *,
    stroke: str = _INK,
    fill: str = "none",
    width: float = 1.5,
) -> None:
    if len(points) < 3:
        return
    elements.append(
        (
            "polygon",
            tuple((float(x), float(y)) for x, y in points),
            {"stroke": stroke, "fill": fill, "width": width},
        )
    )


def _rect(
    elements: list[tuple[Any, ...]],
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    stroke: str = _INK,
    fill: str = "none",
    line_width: float = 1.0,
) -> None:
    elements.append(
        (
            "rect",
            (float(x), float(y), float(width), float(height)),
            {"stroke": stroke, "fill": fill, "width": line_width},
        )
    )


def _circle(
    elements: list[tuple[Any, ...]],
    center: tuple[float, float],
    radius: float,
    *,
    stroke: str = _INK,
    fill: str = "none",
    width: float = 1.5,
) -> None:
    elements.append(
        (
            "circle",
            (float(center[0]), float(center[1]), float(radius)),
            {"stroke": stroke, "fill": fill, "width": width},
        )
    )


def _label(
    elements: list[tuple[Any, ...]],
    position: tuple[float, float],
    text: str,
    *,
    color: str = _INK,
    size: int = 14,
    anchor: str = "start",
) -> None:
    elements.append(
        (
            "text",
            (float(position[0]), float(position[1]), str(text)),
            {"color": color, "size": int(size), "anchor": anchor},
        )
    )


def _arrow(
    elements: list[tuple[Any, ...]],
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = _INK,
    width: float = 1.5,
) -> None:
    _line(elements, start, end, color=color, width=width)
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return
    ux, uy = dx / length, dy / length
    head = min(9.0, length * 0.25)
    base = (end[0] - ux * head, end[1] - uy * head)
    normal = (-uy, ux)
    left = (base[0] + normal[0] * head * 0.45, base[1] + normal[1] * head * 0.45)
    right = (base[0] - normal[0] * head * 0.45, base[1] - normal[1] * head * 0.45)
    _polygon(elements, [end, left, right], stroke=color, fill=color, width=0.5)


@dataclass(slots=True)
class _LabelPlacer:
    boxes: list[tuple[float, float, float, float]]

    def __init__(self) -> None:
        self.boxes = []

    def reserve(self, x: float, y: float, width: float, height: float) -> None:
        self.boxes.append(
            (
                x - width / 2,
                y - height / 2,
                x + width / 2,
                y + height / 2,
            )
        )

    def place(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: int = 11,
    ) -> tuple[float, float]:
        width = max(12.0, len(text) * size * 0.62)
        height = size + 4.0
        candidates = (
            (0, -13),
            (0, 15),
            (14, -9),
            (-14, -9),
            (14, 11),
            (-14, 11),
            (0, -27),
            (0, 29),
            (24, 0),
            (-24, 0),
            (26, -20),
            (-26, -20),
        )
        for dx, dy in candidates:
            cx = min(max(x + dx, width / 2 + 4), WIDTH - width / 2 - 4)
            cy = min(max(y + dy, height / 2 + 4), HEIGHT - height / 2 - 4)
            box = (
                cx - width / 2,
                cy - height / 2,
                cx + width / 2,
                cy + height / 2,
            )
            if any(
                not (
                    box[2] < other[0] or box[0] > other[2] or box[3] < other[1] or box[1] > other[3]
                )
                for other in self.boxes
            ):
                continue
            self.boxes.append(box)
            return (cx, cy)
        self.boxes.append(
            (
                x - width / 2,
                y - height / 2,
                x + width / 2,
                y + height / 2,
            )
        )
        return (x, y)


@dataclass(frozen=True, slots=True)
class _Viewport:
    left: float
    top: float
    right: float
    bottom: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def x(self, value: float) -> float:
        span = self.x_max - self.x_min or 1.0
        return self.left + (value - self.x_min) * (self.right - self.left) / span

    def y(self, value: float) -> float:
        span = self.y_max - self.y_min or 1.0
        return self.bottom - (value - self.y_min) * (self.bottom - self.top) / span

    def point(self, x: float, y: float) -> tuple[float, float]:
        return (self.x(x), self.y(y))


def _viewport(
    points: Sequence[tuple[float, float]],
    *,
    equal_aspect: bool = False,
    margin: int = 52,
) -> _Viewport:
    if not points:
        points = [(0.0, 0.0), (1.0, 1.0)]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0
    x_pad = (x_max - x_min) * 0.08
    y_pad = (y_max - y_min) * 0.10
    x_min -= x_pad
    x_max += x_pad
    y_min -= y_pad
    y_max += y_pad
    left, right = float(margin), float(WIDTH - 24)
    top, bottom = 24.0, float(HEIGHT - margin)
    if not equal_aspect:
        return _Viewport(left, top, right, bottom, x_min, x_max, y_min, y_max)
    scale = min((right - left) / (x_max - x_min), (bottom - top) / (y_max - y_min))
    used_width = (x_max - x_min) * scale
    used_height = (y_max - y_min) * scale
    extra_x = (right - left - used_width) / 2
    extra_y = (bottom - top - used_height) / 2
    return _Viewport(
        left + extra_x,
        top + extra_y,
        right - extra_x,
        bottom - extra_y,
        x_min,
        x_max,
        y_min,
        y_max,
    )


def _ticks(minimum: float, maximum: float, target: int = 5) -> list[float]:
    span = maximum - minimum
    if span <= 0:
        return [minimum]
    raw_step = span / max(1, target)
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = magnitude
    for factor in (1, 2, 5, 10):
        step = factor * magnitude
        if span / step <= target * 1.5:
            break
    start = math.ceil(minimum / step) * step
    values = []
    value = start
    while value <= maximum + step * 0.001:
        values.append(round(value, 10))
        value += step
    return values


def _axes(elements: list[tuple[Any, ...]], viewport: _Viewport) -> None:
    # Light grid, with stronger axes through zero when visible.
    for tick in _ticks(viewport.x_min, viewport.x_max):
        x = viewport.x(tick)
        _line(elements, (x, viewport.top), (x, viewport.bottom), color=_GRID, width=0.7)
    for tick in _ticks(viewport.y_min, viewport.y_max):
        y = viewport.y(tick)
        _line(elements, (viewport.left, y), (viewport.right, y), color=_GRID, width=0.7)
    zero_x = viewport.x(0) if viewport.x_min <= 0 <= viewport.x_max else viewport.left
    zero_y = viewport.y(0) if viewport.y_min <= 0 <= viewport.y_max else viewport.bottom
    _line(elements, (zero_x, viewport.top), (zero_x, viewport.bottom), width=1.2)
    _line(elements, (viewport.left, zero_y), (viewport.right, zero_y), width=1.2)
    for tick in _ticks(viewport.x_min, viewport.x_max):
        if abs(tick) < 1e-9:
            continue
        _label(
            elements,
            (viewport.x(tick), viewport.bottom + 20),
            _fmt(tick),
            color=_MUTED,
            size=11,
            anchor="middle",
        )
    for tick in _ticks(viewport.y_min, viewport.y_max):
        if abs(tick) < 1e-9:
            continue
        _label(
            elements,
            (viewport.left - 8, viewport.y(tick)),
            _fmt(tick),
            color=_MUTED,
            size=11,
            anchor="end",
        )


def _point_labels(
    elements: list[tuple[Any, ...]],
    viewport: _Viewport,
    points: Sequence[tuple[float, float]],
    labels: Sequence[str],
    *,
    color: str = _INK,
) -> None:
    placed: list[tuple[float, float, float, float]] = []
    offsets = (
        (9, -10),
        (9, 14),
        (-9, -10),
        (-9, 14),
        (0, -16),
        (0, 21),
        (17, 3),
        (-17, 3),
    )
    for point, text in zip(points, labels, strict=True):
        px, py = viewport.point(*point)
        width = max(16.0, len(text) * 7.0)
        height = 15.0
        chosen = None
        for dx, dy in offsets:
            x = px + dx - (width / 2 if dx < 0 else 0)
            y = py + dy
            box = (x, y - height, x + width, y + 3)
            if any(
                not (
                    box[2] < other[0] or box[0] > other[2] or box[3] < other[1] or box[1] > other[3]
                )
                for other in placed
            ):
                continue
            chosen = (x, y, box)
            break
        if chosen is None:
            x = px + 9
            y = py - 10
            box = (x, y - height, x + width, y + 3)
            chosen = (x, y, box)
        x, y, box = chosen
        placed.append(box)
        _label(elements, (x, y), text, color=color, size=12)


def _graph_positions(
    count: int,
    *,
    center: tuple[float, float] = (360.0, 265.0),
    radius: float = 175.0,
) -> list[tuple[float, float]]:
    if count == 1:
        return [center]
    return [
        (
            center[0] + radius * math.cos(-math.pi / 2 + 2 * math.pi * index / count),
            center[1] + radius * math.sin(-math.pi / 2 + 2 * math.pi * index / count),
        )
        for index in range(count)
    ]


def _draw_graph(
    elements: list[tuple[Any, ...]],
    vertices: Sequence[Any],
    edges: Sequence[tuple[int, int, Any]],
    *,
    directed: bool = False,
    highlighted: set[int] | None = None,
    node_rings: Mapping[int, str] | None = None,
    labels: Mapping[int, str] | None = None,
    edge_labels: bool = True,
) -> None:
    positions = _graph_positions(len(vertices))
    highlighted = highlighted or set()
    node_rings = node_rings or {}
    labels = labels or {}
    edge_pairs = {(u, v) for u, v, _ in edges}
    placer = _LabelPlacer()
    for center in positions:
        placer.reserve(center[0], center[1], 52, 52)
    for u, v, weight in edges:
        start = positions[u]
        end = positions[v]
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy) or 1.0
        label_side = 0
        normal = (0.0, 0.0)
        if directed and u != v and (v, u) in edge_pairs:
            low, high = sorted((u, v))
            base_start = positions[low]
            base_end = positions[high]
            base_dx = base_end[0] - base_start[0]
            base_dy = base_end[1] - base_start[1]
            base_length = math.hypot(base_dx, base_dy) or 1.0
            normal = (-base_dy / base_length, base_dx / base_length)
            label_side = 1 if u == low else -1
            offset = 8.0 * label_side
            start = (start[0] + normal[0] * offset, start[1] + normal[1] * offset)
            end = (end[0] + normal[0] * offset, end[1] + normal[1] * offset)
        # Stop lines at node boundaries.
        trimmed_start = (start[0] + dx / length * 20, start[1] + dy / length * 20)
        trimmed_end = (end[0] - dx / length * 20, end[1] - dy / length * 20)
        if directed:
            _arrow(elements, trimmed_start, trimmed_end, color=_MUTED, width=1.3)
        else:
            _line(elements, trimmed_start, trimmed_end, color=_MUTED, width=1.3)
        if edge_labels and weight is not None:
            mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            if label_side:
                mid = (
                    mid[0] + normal[0] * 10 * label_side,
                    mid[1] + normal[1] * 10 * label_side,
                )
            lx, ly = placer.place(mid[0], mid[1], _text(weight), size=11)
            _label(
                elements,
                (lx, ly),
                _text(weight),
                color=_MUTED,
                size=11,
                anchor="middle",
            )
    for index, vertex in enumerate(vertices):
        center = positions[index]
        _circle(elements, center, 19, stroke=_BLUE, fill="#eff6ff", width=2)
        ring_color = node_rings.get(index)
        if ring_color is None and index in highlighted:
            ring_color = _AMBER
        if ring_color is not None:
            _circle(elements, center, 23, stroke=ring_color, fill="none", width=2)
        _label(
            elements,
            (center[0], center[1] + 4),
            labels.get(index, str(vertex)),
            size=13,
            anchor="middle",
        )


def _render_triangle(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    points = [tuple(map(float, point)) for point in _inputs(spec)["points"]]
    elements: list[tuple[Any, ...]] = []
    viewport = _viewport(points, equal_aspect=True)
    _axes(elements, viewport)
    projected = [viewport.point(*point) for point in points]
    _polygon(elements, projected, fill=_LIGHT_BLUE, stroke=_BLUE, width=2.2)
    for point in projected:
        _circle(elements, point, 4.5, stroke=_BLUE, fill=_BLUE)
    _point_labels(
        elements,
        viewport,
        points,
        [f"({_fmt(x)}, {_fmt(y)})" for x, y in points],
    )
    return elements


def _render_convex_hull(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    points = [tuple(map(float, point)) for point in _inputs(spec)["points"]]
    elements: list[tuple[Any, ...]] = []
    viewport = _viewport(points, equal_aspect=True)
    _axes(elements, viewport)
    for point in points:
        _circle(elements, viewport.point(*point), 5, stroke=_BLUE, fill=_BLUE)
    _point_labels(
        elements,
        viewport,
        points,
        [f"({_fmt(x)}, {_fmt(y)})" for x, y in points],
    )
    return elements


def _render_circle_geometry(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    mode = values["mode"]
    elements: list[tuple[Any, ...]] = []
    if mode == "line_circle":
        radius = math.sqrt(float(values["radius_sq"]))
        d = float(values["d"])
        viewport = _viewport(
            [(-radius, -radius), (radius, radius), (d, -radius), (d, radius)],
            equal_aspect=True,
        )
        _axes(elements, viewport)
        _circle(
            elements,
            viewport.point(0, 0),
            radius * (viewport.right - viewport.left) / (viewport.x_max - viewport.x_min),
            stroke=_BLUE,
            fill="none",
            width=2,
        )
        _line(
            elements,
            (viewport.x(d), viewport.top),
            (viewport.x(d), viewport.bottom),
            color=_RED,
            width=1.8,
            dash="7 5",
        )
        _circle(elements, viewport.point(0, 0), 4, stroke=_BLUE, fill=_BLUE)
        _label(elements, (viewport.x(d) + 7, viewport.top + 18), f"x = {_fmt(d)}", color=_RED)
    elif mode == "circle_circle":
        center1 = tuple(map(float, values["center1"]))
        center2 = tuple(map(float, values["center2"]))
        r1 = math.sqrt(float(values["radius_sq1"]))
        r2 = math.sqrt(float(values["radius_sq2"]))
        extra = tuple(map(float, values["extra_point"]))
        viewport = _viewport(
            [
                (center1[0] - r1, center1[1] - r1),
                (center1[0] + r1, center1[1] + r1),
                (center2[0] - r2, center2[1] - r2),
                (center2[0] + r2, center2[1] + r2),
                extra,
            ],
            equal_aspect=True,
        )
        _axes(elements, viewport)
        scale = (viewport.right - viewport.left) / (viewport.x_max - viewport.x_min)
        _circle(elements, viewport.point(*center1), r1 * scale, stroke=_BLUE, width=2)
        _circle(elements, viewport.point(*center2), r2 * scale, stroke=_PURPLE, width=2)
        _circle(elements, viewport.point(*center1), 4, stroke=_BLUE, fill=_BLUE)
        _circle(elements, viewport.point(*center2), 4, stroke=_PURPLE, fill=_PURPLE)
        _circle(elements, viewport.point(*extra), 4.5, stroke=_GREEN, fill=_GREEN)
        _point_labels(elements, viewport, [center1, center2, extra], ["O1", "O2", "P"])
    else:
        point = tuple(map(float, values["point"]))
        a, b, c = (float(value) for value in values["line"])
        line_points = []
        if abs(b) > 1e-9:
            for x in (-20.0, 20.0):
                line_points.append((x, -(a * x + c) / b))
        elif abs(a) > 1e-9:
            x = -c / a
            line_points = [(x, -20.0), (x, 20.0)]
        viewport = _viewport([point, *line_points], equal_aspect=True)
        _axes(elements, viewport)
        if line_points:
            _line(
                elements,
                viewport.point(*line_points[0]),
                viewport.point(*line_points[1]),
                color=_RED,
                width=1.8,
            )
        _circle(elements, viewport.point(*point), 5, stroke=_BLUE, fill=_BLUE)
        _point_labels(elements, viewport, [point], [f"P({_fmt(point[0])}, {_fmt(point[1])})"])
    return elements


def _render_lattice_polytope(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    mode = values["mode"]
    elements: list[tuple[Any, ...]] = []
    if mode == "rectangle":
        width = float(values["width"])
        height = float(values["height"])
        points = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
        polygon = True
    elif mode == "right_triangle":
        base = float(values["base"])
        height = float(values["height"])
        points = [(0.0, 0.0), (base, 0.0), (0.0, height)]
        polygon = True
    else:
        points = [tuple(map(float, point)) for point in values["points"]]
        polygon = False
    viewport = _viewport(points, equal_aspect=True)
    _axes(elements, viewport)
    # A small lattice grid emphasizes the input lattice without computing counts.
    for x in range(math.floor(viewport.x_min), math.ceil(viewport.x_max) + 1):
        for y in range(math.floor(viewport.y_min), math.ceil(viewport.y_max) + 1):
            px, py = viewport.point(x, y)
            _circle(elements, (px, py), 1.3, stroke=_GRID, fill=_GRID, width=0.5)
    if polygon:
        _polygon(
            elements,
            [viewport.point(*point) for point in points],
            fill=_LIGHT_BLUE,
            stroke=_BLUE,
            width=2,
        )
    for point in points:
        _circle(elements, viewport.point(*point), 4.5, stroke=_BLUE, fill=_BLUE)
    _point_labels(
        elements,
        viewport,
        points,
        [f"({_fmt(x)}, {_fmt(y)})" for x, y in points],
    )
    return elements


def _project3(point: Sequence[float]) -> tuple[float, float]:
    x, y, z = point
    return (x - 0.58 * y, z + 0.32 * y)


def _plane_basis(
    normal: Sequence[float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    nx, ny, nz = normal
    first = (1.0, 0.0, -nx / nz) if abs(nz) >= abs(nx) and abs(nz) >= abs(ny) else (-ny, nx, 0.0)
    length = math.sqrt(sum(value * value for value in first))
    first = tuple(value / length for value in first)
    second = (
        ny * first[2] - nz * first[1],
        nz * first[0] - nx * first[2],
        nx * first[1] - ny * first[0],
    )
    return first, second


def _render_reflection(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    dimension = int(values["dimension"])
    normal = [float(value) for value in values["normal"]]
    raw_points = [[float(value) for value in point] for point in values["points"]]
    elements: list[tuple[Any, ...]] = []
    if dimension == 2:
        points = [(point[0], point[1]) for point in raw_points]
        n2 = (normal[0], normal[1])
        length = math.hypot(*n2) or 1.0
        direction = (-n2[1] / length, n2[0] / length)
        line_points = [
            (-direction[0] * 100, -direction[1] * 100),
            (direction[0] * 100, direction[1] * 100),
        ]
        viewport = _viewport([*points, *line_points, (0.0, 0.0)], equal_aspect=True)
        _axes(elements, viewport)
        _line(
            elements,
            viewport.point(*line_points[0]),
            viewport.point(*line_points[1]),
            color=_PURPLE,
            width=2,
        )
        _arrow(
            elements,
            viewport.point(0, 0),
            viewport.point(normal[0], normal[1]),
            color=_PURPLE,
            width=2,
        )
        projected = [viewport.point(*point) for point in points]
        for point in projected:
            _circle(elements, point, 4.5, stroke=_BLUE, fill=_BLUE)
        _point_labels(
            elements,
            viewport,
            points,
            [f"P{index + 1}" for index in range(len(points))],
        )
        _label(elements, (viewport.x(normal[0]) + 7, viewport.y(normal[1])), "n", color=_PURPLE)
    else:
        projected3 = [_project3(point) for point in raw_points]
        first, second = _plane_basis(normal)
        scale = max(
            1.0,
            max(
                (math.hypot(point[0], point[1]) for point in projected3),
                default=1.0,
            ),
        )
        basis_points = []
        for factor1, factor2 in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
            vector = [
                (factor1 * first[index] + factor2 * second[index]) * scale * 0.9
                for index in range(3)
            ]
            basis_points.append(_project3(vector))
        viewport = _viewport([*projected3, *basis_points, (0.0, 0.0)], equal_aspect=True)
        _polygon(
            elements,
            [viewport.point(*point) for point in basis_points],
            stroke=_PURPLE,
            fill="#f3e8ff",
            width=1.2,
        )
        normal_tip = _project3(normal)
        _arrow(
            elements,
            viewport.point(0, 0),
            viewport.point(*normal_tip),
            color=_PURPLE,
            width=2,
        )
        projected = [viewport.point(*point) for point in projected3]
        for point in projected:
            _circle(elements, point, 4.5, stroke=_BLUE, fill=_BLUE)
        _point_labels(
            elements,
            viewport,
            projected3,
            [f"P{index + 1}" for index in range(len(projected3))],
        )
        _label(
            elements,
            (viewport.point(*normal_tip)[0] + 7, viewport.point(*normal_tip)[1]),
            "n",
            color=_PURPLE,
        )
    return elements


def _render_random_walk(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    count = int(values["vertices"])
    edges = [(int(u), int(v), None) for u, v in values["edges"]]
    elements: list[tuple[Any, ...]] = []
    _draw_graph(elements, list(range(count)), edges)
    return elements


def _render_spanning_paths(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    count = int(values["n"])
    source = int(values["source"])
    edges = [(int(u), int(v), int(weight)) for u, v, weight in values["edges"]]
    elements: list[tuple[Any, ...]] = []
    _draw_graph(elements, list(range(count)), edges, highlighted={source})
    _label(elements, (30, 30), f"source = {source}", color=_AMBER, size=13)
    return elements


def _render_turan(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    count = int(values["n"])
    order = [int(value) for value in values["vertex_order"]]
    positions = _graph_positions(count)
    elements: list[tuple[Any, ...]] = []
    # Only the supplied ordering is shown; the partition and invariants are not.
    _label(elements, (30, 30), f"r = {values['r']}", color=_MUTED, size=13)
    _label(
        elements,
        (30, 52),
        "vertex_order = [" + ", ".join(map(str, order)) + "]",
        color=_MUTED,
        size=12,
    )
    for position, vertex in enumerate(order):
        center = positions[position]
        _circle(elements, center, 19, stroke=_BLUE, fill="#eff6ff", width=2)
        _label(elements, (center[0], center[1] + 4), str(vertex), size=13, anchor="middle")
    return elements


def _render_network_flow(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    count = int(values["n"])
    source = int(values["source"])
    sink = int(values["sink"])
    edges = [(int(u), int(v), int(capacity)) for u, v, capacity in values["edges"]]
    elements: list[tuple[Any, ...]] = []
    _draw_graph(
        elements,
        list(range(count)),
        edges,
        directed=True,
        node_rings={source: _GREEN, sink: _RED},
    )
    _label(elements, (30, 30), f"source = {source}, sink = {sink}", color=_MUTED, size=13)
    return elements


def _render_automaton(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    raw_states = values["states"]
    states = list(range(raw_states)) if isinstance(raw_states, int) else list(raw_states)
    index = {state: position for position, state in enumerate(states)}
    alphabet = list(values["alphabet"])
    accepting = {int(state) for state in values["accepting"]}
    positions = _graph_positions(len(states), radius=165)
    elements: list[tuple[Any, ...]] = []
    placer = _LabelPlacer()
    for center in positions:
        placer.reserve(center[0], center[1], 54, 54)
    grouped: dict[tuple[int, int], list[str]] = {}
    for row, source in enumerate(states):
        for column, symbol in enumerate(alphabet):
            destination = values["transition_table"][row][column]
            grouped.setdefault((source, destination), []).append(str(symbol))
    for (source, destination), symbols in sorted(grouped.items()):
        start = positions[index[source]]
        end = positions[index[destination]]
        if source == destination:
            # Self-loop schematic.
            _circle(elements, (start[0], start[1] - 28), 12, stroke=_MUTED, width=1.2)
            lx, ly = placer.place(start[0], start[1] - 52, ",".join(symbols), size=10)
            _label(
                elements,
                (lx, ly),
                ",".join(symbols),
                color=_MUTED,
                size=10,
                anchor="middle",
            )
            continue
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy) or 1.0
        trimmed_start = (start[0] + dx / length * 20, start[1] + dy / length * 20)
        trimmed_end = (end[0] - dx / length * 20, end[1] - dy / length * 20)
        _arrow(elements, trimmed_start, trimmed_end, color=_MUTED, width=1.2)
        mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        lx, ly = placer.place(mid[0], mid[1], ",".join(symbols), size=10)
        _label(
            elements,
            (lx, ly),
            ",".join(symbols),
            color=_MUTED,
            size=10,
            anchor="middle",
        )
    for state, center in zip(states, positions, strict=True):
        _circle(elements, center, 19, stroke=_BLUE, fill="#eff6ff", width=2)
        if state in accepting:
            _circle(elements, center, 15, stroke=_BLUE, fill="none", width=1.2)
        _label(elements, (center[0], center[1] + 4), str(state), size=12, anchor="middle")
    start_center = positions[index[int(values["start"])]]
    _arrow(
        elements,
        (start_center[0] - 48, start_center[1]),
        (start_center[0] - 24, start_center[1]),
        color=_GREEN,
        width=1.8,
    )
    _label(elements, (30, 510), f"input word = {values['input_word']}", color=_MUTED, size=12)
    return elements


def _cover_relation(
    elements: Sequence[Any], relation: set[tuple[Any, Any]]
) -> list[tuple[Any, Any]]:
    covers = []
    for left, right in sorted(relation, key=lambda pair: (_text(pair[0]), _text(pair[1]))):
        if left == right:
            continue
        if not any(
            left != middle != right and (left, middle) in relation and (middle, right) in relation
            for middle in elements
        ):
            covers.append((left, right))
    return covers


def _ranked_lattice_positions(
    elements_list: Sequence[Any],
    covers: Sequence[tuple[Any, Any]],
) -> dict[Any, tuple[float, float]]:
    predecessors: dict[Any, list[Any]] = {element: [] for element in elements_list}
    for left, right in covers:
        predecessors[right].append(left)
    depth: dict[Any, int] = {}

    def rank(element: Any) -> int:
        if element in depth:
            return depth[element]
        if not predecessors[element]:
            depth[element] = 0
        else:
            depth[element] = 1 + max(rank(parent) for parent in predecessors[element])
        return depth[element]

    for element in elements_list:
        rank(element)
    levels: dict[int, list[Any]] = {}
    for element in elements_list:
        levels.setdefault(depth[element], []).append(element)
    positions: dict[Any, tuple[float, float]] = {}
    max_level = max(levels, default=0)
    for level in sorted(levels):
        members = sorted(levels[level], key=_text)
        y = 470 - (level / max(1, max_level)) * 390
        for index, element in enumerate(members):
            x = 360 + (index - (len(members) - 1) / 2) * min(110, 620 / max(1, len(members)))
            positions[element] = (x, y)
    return positions


def _render_divisibility_lattice(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    universe = list(values["universe"])
    relation = {(left, right) for left in universe for right in universe if right % left == 0}
    covers = _cover_relation(universe, relation)
    positions = _ranked_lattice_positions(universe, covers)
    elements: list[tuple[Any, ...]] = []
    for left, right in covers:
        _line(elements, positions[left], positions[right], color=_MUTED, width=1.2)
    for value in universe:
        center = positions[value]
        color = _AMBER if value in {values["a"], values["b"]} else _BLUE
        _circle(elements, center, 17, stroke=color, fill="#eff6ff", width=2)
        if value in {values["a"], values["b"]}:
            _circle(elements, center, 21, stroke=color, fill="none", width=1.5)
        _label(elements, (center[0], center[1] + 4), str(value), size=11, anchor="middle")
    return elements


def _render_finite_lattice(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    universe = list(values["elements"])
    relation = {(left, right) for left, right in values["order_pairs"]}
    covers = _cover_relation(universe, relation)
    positions = _ranked_lattice_positions(universe, covers)
    elements: list[tuple[Any, ...]] = []
    for left, right in covers:
        _line(elements, positions[left], positions[right], color=_MUTED, width=1.2)
    for value in universe:
        center = positions[value]
        _circle(elements, center, 16, stroke=_BLUE, fill="#eff6ff", width=1.8)
        _label(elements, (center[0], center[1] + 4), str(value), size=11, anchor="middle")
    return elements


def _number_line(
    elements: list[tuple[Any, ...]],
    x_min: float,
    x_max: float,
    *,
    y: float = 430.0,
) -> tuple[float, float]:
    _line(elements, (70, y), (680, y), width=1.5)
    for tick in _ticks(x_min, x_max, target=8):
        x = 70 + (tick - x_min) * 610 / (x_max - x_min or 1)
        _line(elements, (x, y - 5), (x, y + 5), width=1)
        _label(elements, (x, y + 23), _fmt(tick), color=_MUTED, size=11, anchor="middle")
    return (70.0, 680.0)


def _render_interval_union(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    intervals = [(float(left), float(right)) for left, right in _inputs(spec)["intervals"]]
    elements: list[tuple[Any, ...]] = []
    x_min = min(left for left, _ in intervals)
    x_max = max(right for _, right in intervals)
    pad = max(1.0, (x_max - x_min) * 0.12)
    x_min -= pad
    x_max += pad
    left, right = _number_line(elements, x_min, x_max)
    scale = (right - left) / (x_max - x_min)
    for index, (start, end) in enumerate(intervals):
        y = 150 + index * 48
        x0 = left + (start - x_min) * scale
        x1 = left + (end - x_min) * scale
        _rect(elements, x0, y - 14, x1 - x0, 28, stroke=_BLUE, fill=_LIGHT_BLUE, line_width=2)
        _circle(elements, (x0, y), 5, stroke=_BLUE, fill=_BLUE)
        _circle(elements, (x1, y), 5, stroke=_BLUE, fill=_BLUE)
        _label(
            elements,
            ((x0 + x1) / 2, y - 22),
            f"[{_fmt(start)}, {_fmt(end)}]",
            size=12,
            anchor="middle",
        )
    return elements


def _render_interval_topology(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    intervals = list(_inputs(spec)["intervals"])
    elements: list[tuple[Any, ...]] = []
    x_min = min(float(item["left"]) for item in intervals)
    x_max = max(float(item["right"]) for item in intervals)
    pad = max(1.0, (x_max - x_min) * 0.12)
    x_min -= pad
    x_max += pad
    left, right = _number_line(elements, x_min, x_max)
    scale = (right - left) / (x_max - x_min)
    for index, item in enumerate(intervals):
        start = float(item["left"])
        end = float(item["right"])
        y = 145 + index * 52
        x0 = left + (start - x_min) * scale
        x1 = left + (end - x_min) * scale
        _line(elements, (x0, y), (x1, y), color=_BLUE, width=3)
        for x, closed in ((x0, bool(item["left_closed"])), (x1, bool(item["right_closed"]))):
            _circle(
                elements,
                (x, y),
                7,
                stroke=_BLUE,
                fill=_BLUE if closed else _BACKGROUND,
                width=2,
            )
        _label(
            elements,
            ((x0 + x1) / 2, y - 22),
            (
                f"{'[' if item['left_closed'] else '('}"
                f"{_fmt(start)}, {_fmt(end)}"
                f"{']' if item['right_closed'] else ')'}"
            ),
            size=12,
            anchor="middle",
        )
    return elements


def _render_step_density(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    breakpoints = [_as_float(value) for value in values["breakpoints"]]
    weights = [float(value) for value in values["weights"]]
    events = [(_as_float(left), _as_float(right)) for left, right in values["events"]]
    elements: list[tuple[Any, ...]] = []
    x_min, x_max = breakpoints[0], breakpoints[-1]
    y_max = max(weights + [1.0]) * 1.25
    viewport = _Viewport(80, 30, 680, 420, x_min, x_max, 0, y_max)
    _axes(elements, viewport)
    for index, weight in enumerate(weights):
        start, end = breakpoints[index], breakpoints[index + 1]
        x0, x1 = viewport.x(start), viewport.x(end)
        y = viewport.y(weight)
        _line(elements, (x0, y), (x1, y), color=_BLUE, width=3)
        if index:
            previous_y = viewport.y(weights[index - 1])
            _line(elements, (x0, previous_y), (x0, y), color=_BLUE, width=1.2, dash="4 3")
        _label(
            elements,
            ((x0 + x1) / 2, y - 12),
            f"w = {_fmt(weight)}",
            color=_BLUE,
            size=12,
            anchor="middle",
        )
    for index, (start, end) in enumerate(events):
        x0, x1 = viewport.x(start), viewport.x(end)
        _rect(
            elements,
            x0,
            viewport.bottom - 24,
            x1 - x0,
            24,
            stroke=_GREEN,
            fill="#d1fae5",
            line_width=1.2,
        )
        _label(
            elements,
            ((x0 + x1) / 2, viewport.bottom + 24),
            f"E{index + 1}",
            color=_GREEN,
            size=11,
            anchor="middle",
        )
    return elements


def _render_linear_program(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    a, b, c = int(values["a"]), int(values["b"]), int(values["c"])
    x_intercept = c / a
    y_intercept = c / b
    viewport = _viewport(
        [(0, 0), (x_intercept, 0), (0, y_intercept)],
        equal_aspect=True,
        margin=62,
    )
    elements: list[tuple[Any, ...]] = []
    _axes(elements, viewport)
    line_start = viewport.point(x_intercept, 0)
    line_end = viewport.point(0, y_intercept)
    _line(
        elements,
        line_start,
        line_end,
        color=_RED,
        width=2.4,
    )
    dx = line_end[0] - line_start[0]
    dy = line_end[1] - line_start[1]
    line_length = math.hypot(dx, dy) or 1.0
    normal_x, normal_y = -dy / line_length, dx / line_length
    if normal_y > 0:
        normal_x, normal_y = -normal_x, -normal_y
    label_x = (line_start[0] + line_end[0]) / 2 + normal_x * 25
    label_y = (line_start[1] + line_end[1]) / 2 + normal_y * 25
    equation = f"{a}x + {b}y = {c}"
    pill_width = len(equation) * 13 * 0.62 + 16
    _rect(
        elements,
        label_x - pill_width / 2,
        label_y - 13,
        pill_width,
        22,
        stroke=_BACKGROUND,
        fill=_BACKGROUND,
        line_width=0,
    )
    _label(
        elements,
        (label_x, label_y),
        equation,
        color=_RED,
        size=13,
        anchor="middle",
    )
    # Only the constraint boundary and input objective coefficients are shown.
    _label(
        elements,
        (55, 30),
        f"objective: {values['p']}x + {values['q']}y",
        color=_MUTED,
        size=13,
    )
    return elements


def _curve_segments(
    x_values: Sequence[float],
    function,
) -> list[list[tuple[float, float]]]:
    segments: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for x in x_values:
        try:
            y = function(x)
        except (ValueError, ZeroDivisionError):
            y = None
        if y is None or not math.isfinite(y) or abs(y) > 1e6:
            if current:
                segments.append(current)
                current = []
            continue
        current.append((x, y))
    if current:
        segments.append(current)
    return segments


def _render_plane_curve_tangent(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    degree = int(values["degree"])
    a = float(values["a"])
    b = float(values["b"])
    point = tuple(map(float, values["point"]))
    center = point[0]
    x_values = [center - 8 + index * 16 / 320 for index in range(321)]

    def radicand(x: float) -> float:
        return x**degree + a * x + b

    positive = _curve_segments(
        x_values, lambda x: math.sqrt(radicand(x)) if radicand(x) >= 0 else None
    )
    negative = _curve_segments(
        x_values, lambda x: -math.sqrt(radicand(x)) if radicand(x) >= 0 else None
    )
    all_points = [point]
    for segment in [*positive, *negative]:
        all_points.extend(segment)
    viewport = _viewport(all_points, equal_aspect=False)
    elements: list[tuple[Any, ...]] = []
    _axes(elements, viewport)
    for segment in [*positive, *negative]:
        _polyline(elements, [viewport.point(*value) for value in segment], color=_BLUE, width=2)
    _circle(elements, viewport.point(*point), 5, stroke=_RED, fill=_RED)
    _point_labels(elements, viewport, [point], [f"P({_fmt(point[0])}, {_fmt(point[1])})"])
    return elements


def _render_curve_intersection(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    mode = values["mode"]
    if mode == "line_conic":
        A, x1, x2 = float(values["A"]), float(values["x1"]), float(values["x2"])
        m, c = float(values["m"]), float(values["c"])

        def first(x: float) -> float:
            return A * (x - x1) * (x - x2) + m * x + c

        def second(x: float) -> float:
            return m * x + c

        center = (x1 + x2) / 2
    elif mode == "conic_conic":
        A1, B1, C1 = float(values["A1"]), float(values["B1"]), float(values["C1"])
        A2, B2, C2 = float(values["A2"]), float(values["B2"]), float(values["C2"])

        def first(x: float) -> float:
            return A1 * x * x + B1 * x + C1

        def second(x: float) -> float:
            return A2 * x * x + B2 * x + C2

        center = 0.0
    else:
        A = float(values["A"])
        x1, x2, x3 = float(values["x1"]), float(values["x2"]), float(values["x3"])
        m, c = float(values["m"]), float(values["c"])

        def first(x: float) -> float:
            return A * (x - x1) * (x - x2) * (x - x3) + m * x + c

        def second(x: float) -> float:
            return m * x + c

        center = (x1 + x2 + x3) / 3
    x_values = [center - 10 + index * 20 / 400 for index in range(401)]
    first_segments = _curve_segments(x_values, first)
    second_segments = _curve_segments(x_values, second)
    all_points = [point for segment in [*first_segments, *second_segments] for point in segment]
    if len(all_points) > 800:
        all_points = all_points[:: max(1, len(all_points) // 800)]
    viewport = _viewport(all_points or [(0, 0), (1, 1)])
    elements: list[tuple[Any, ...]] = []
    _axes(elements, viewport)
    for segment in first_segments:
        _polyline(elements, [viewport.point(*point) for point in segment], color=_BLUE, width=2)
    for segment in second_segments:
        _polyline(elements, [viewport.point(*point) for point in segment], color=_RED, width=1.8)
    return elements


def _render_quadrature(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    coefficients = [float(value) for value in values["coefficients"]]
    left = float(values["a"])
    right = float(values["b"])
    panels = int(values["n"])

    def polynomial(x: float) -> float:
        return sum(coefficient * x**power for power, coefficient in enumerate(coefficients))

    x_values = [left + (right - left) * index / 300 for index in range(301)]
    curve = [(x, polynomial(x)) for x in x_values]
    nodes = [left + (right - left) * index / panels for index in range(panels + 1)]
    node_points = [(x, polynomial(x)) for x in nodes]
    viewport = _viewport([*curve, *node_points, (left, 0.0), (right, 0.0)])
    elements: list[tuple[Any, ...]] = []
    _axes(elements, viewport)
    _polyline(elements, [viewport.point(*point) for point in curve], color=_BLUE, width=2.2)
    for x, y in node_points:
        _line(
            elements,
            viewport.point(x, 0),
            viewport.point(x, y),
            color=_MUTED,
            width=1,
            dash="4 3",
        )
        _circle(elements, viewport.point(x, y), 3.5, stroke=_RED, fill=_RED, width=1)
    _label(elements, (30, 30), f"panels = {panels}", color=_MUTED, size=13)
    return elements


def _render_composite(spec: Mapping[str, Any], *, inverse: bool = False) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    raw_layers = list(values["layers"])
    layers = []
    for layer in raw_layers:
        thickness = layer[0]
        conductivity = layer[1]
        layers.append((None if thickness is None else float(thickness), float(conductivity)))
    known_width = max((thickness for thickness, _ in layers if thickness is not None), default=1.0)
    display_widths = [
        thickness if thickness is not None else known_width for thickness, _ in layers
    ]
    total = sum(display_widths) or 1.0
    elements: list[tuple[Any, ...]] = []
    left = 70.0
    top = 155.0
    height = 210.0
    available = 580.0
    for index, ((thickness, conductivity), display_width) in enumerate(
        zip(layers, display_widths, strict=True)
    ):
        width = available * display_width / total
        fill = "#dbeafe" if index % 2 == 0 else "#e0e7ff"
        _rect(elements, left, top, width, height, stroke=_INK, fill=fill, line_width=1.5)
        _label(
            elements,
            (left + width / 2, top + 95),
            f"k = {_fmt(conductivity)}",
            size=13,
            anchor="middle",
        )
        thickness_text = "?" if thickness is None else _fmt(thickness)
        _label(
            elements,
            (left + width / 2, top + 122),
            f"L = {thickness_text}",
            size=12,
            anchor="middle",
        )
        left += width
    _label(
        elements,
        (70, 125),
        f"T_left = {values['left_temperature']}",
        color=_RED,
        size=13,
    )
    _label(
        elements,
        (650, 125),
        f"T_right = {values['right_temperature']}",
        color=_BLUE,
        size=13,
        anchor="end",
    )
    if inverse:
        _label(
            elements,
            (360, 420),
            f"target flux = {values['target_flux']}",
            color=_MUTED,
            size=13,
            anchor="middle",
        )
    else:
        _label(
            elements,
            (360, 420),
            "series thermal-resistance schematic",
            color=_MUTED,
            size=13,
            anchor="middle",
        )
    return elements


def _render_channel(spec: Mapping[str, Any], *, inverse: bool = False) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    height_value = float(values["height"])
    elements: list[tuple[Any, ...]] = []
    left, right = 100.0, 640.0
    bottom, top = 390.0, 140.0
    _line(elements, (left, bottom), (right, bottom), width=4)
    _line(elements, (left, top), (right, top), width=4)
    _label(elements, (left, bottom + 30), "y = 0, u = 0", size=13)
    _label(
        elements,
        (left, top - 18),
        f"y = {_fmt(height_value)}, u = {values['top_velocity']}",
        size=13,
    )
    for x in range(140, 620, 70):
        _arrow(elements, (x, bottom - 8), (x, top + 8), color=_GRID, width=1)
    if inverse:
        _label(elements, (55, 45), "unknown G", color=_RED, size=14)
        _label(
            elements,
            (55, 72),
            f"G_slope = {values['gradient_slope']}, mu = {values['viscosity']}",
            color=_MUTED,
            size=12,
        )
        _label(
            elements,
            (55, 480),
            f"target profile: {values['target_profile']}",
            color=_MUTED,
            size=11,
        )
    else:
        _label(
            elements,
            (55, 45),
            f"G = {values['gradient']}, G_slope = {values['gradient_slope']}",
            color=_MUTED,
            size=12,
        )
        _label(
            elements,
            (55, 72),
            f"mu = {values['viscosity']}",
            color=_MUTED,
            size=12,
        )
    return elements


def _render_elliptic(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    n = int(values["n"])
    boundary = values["boundary_values"]
    source = values["source"]
    elements: list[tuple[Any, ...]] = []
    size = n + 2
    cell = min(72.0, 500.0 / size)
    left = (WIDTH - cell * size) / 2
    top = 75.0
    for row in range(size):
        for column in range(size):
            x = left + column * cell
            y = top + row * cell
            is_boundary = row in {0, size - 1} or column in {0, size - 1}
            _rect(
                elements,
                x,
                y,
                cell,
                cell,
                stroke=_MUTED,
                fill="#f1f5f9" if is_boundary else "#eff6ff",
                line_width=1,
            )
            if is_boundary:
                text = str(boundary[row][column])
                color = _MUTED
            else:
                text = f"f={source[row - 1][column - 1]}"
                color = _BLUE
            _label(
                elements,
                (x + cell / 2, y + cell / 2 + 4),
                text,
                color=color,
                size=11,
                anchor="middle",
            )
    _label(
        elements,
        (30, 40),
        f"h = {values['h']}, Dirichlet boundary values and interior source",
        color=_MUTED,
        size=12,
    )
    return elements


def _render_ftcs(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    values = _inputs(spec)
    initial = list(values["interior_initial"])
    cells = [values["left_boundary"], *initial, values["right_boundary"]]
    elements: list[tuple[Any, ...]] = []
    cell_width = min(82.0, 620.0 / len(cells))
    left = (WIDTH - cell_width * len(cells)) / 2
    top = 185.0
    for index, value in enumerate(cells):
        x = left + index * cell_width
        boundary = index in {0, len(cells) - 1}
        _rect(
            elements,
            x,
            top,
            cell_width,
            84,
            stroke=_INK,
            fill="#f1f5f9" if boundary else "#eff6ff",
            line_width=1.3,
        )
        _label(
            elements,
            (x + cell_width / 2, top + 48),
            str(value),
            color=_MUTED if boundary else _BLUE,
            size=12,
            anchor="middle",
        )
    _label(elements, (left, top - 20), "t = 0", color=_MUTED, size=12)
    _label(
        elements,
        (360, 80),
        f"alpha = {values['alpha']}, dx = {values['dx']}, dt = {values['dt']}",
        color=_MUTED,
        size=13,
        anchor="middle",
    )
    _label(
        elements,
        (360, 112),
        f"steps = {values['steps']} (future values not shown)",
        color=_MUTED,
        size=12,
        anchor="middle",
    )
    _arrow(elements, (120, 330), (600, 330), color=_MUTED, width=1.4)
    _label(elements, (615, 335), "x", color=_MUTED, size=13)
    return elements


def _scene_for(spec: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    task = _canonical_task(spec)
    if task == "triangle_double_area":
        return _render_triangle(spec)
    if task == "convex_hull_double_area":
        return _render_convex_hull(spec)
    if task == "circle_geometry":
        return _render_circle_geometry(spec)
    if task == "lattice_polytope":
        return _render_lattice_polytope(spec)
    if task == "reflection_isometry":
        return _render_reflection(spec)
    if task == "random_walk_stationary":
        return _render_random_walk(spec)
    if task == "msc05_graph_spanning_paths":
        return _render_spanning_paths(spec)
    if task == "turan_graph":
        return _render_turan(spec)
    if task == "network_flow":
        return _render_network_flow(spec)
    if task == "finite_automaton":
        return _render_automaton(spec)
    if task == "divisibility_lattice":
        return _render_divisibility_lattice(spec)
    if task == "finite_lattice":
        return _render_finite_lattice(spec)
    if task == "interval_union_measure":
        return _render_interval_union(spec)
    if task == "interval_topology":
        return _render_interval_topology(spec)
    if task == "step_density_probability":
        return _render_step_density(spec)
    if task == "linear_program_triangle":
        return _render_linear_program(spec)
    if task == "plane_curve_tangent":
        return _render_plane_curve_tangent(spec)
    if task == "curve_intersection":
        return _render_curve_intersection(spec)
    if task == "quadrature_error":
        return _render_quadrature(spec)
    if task == "composite_conduction":
        return _render_composite(spec)
    if task == "inverse_composite_conduction":
        return _render_composite(spec, inverse=True)
    if task == "channel_flow_profile":
        return _render_channel(spec)
    if task == "inverse_channel_flow":
        return _render_channel(spec, inverse=True)
    if task == "elliptic_finite_difference":
        return _render_elliptic(spec)
    if task == "ftcs_heat":
        return _render_ftcs(spec)
    raise ValueError(f"unsupported diagram task_type: {task}")


def _svg_scene(elements: Sequence[tuple[Any, ...]]) -> str:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img">',
        f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="{_BACKGROUND}"/>',
        f'<g font-family="{_FONT}" fill="{_INK}" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for kind, data, style in elements:
        if kind == "line":
            dash = f' stroke-dasharray="{style["dash"]}"' if style.get("dash") else ""
            lines.append(
                f'<line x1="{_fmt(data[0])}" y1="{_fmt(data[1])}" '
                f'x2="{_fmt(data[2])}" y2="{_fmt(data[3])}" '
                f'stroke="{style["color"]}" stroke-width="{_fmt(style["width"])}"{dash}/>'
            )
        elif kind == "polyline":
            points = " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in data)
            dash = f' stroke-dasharray="{style["dash"]}"' if style.get("dash") else ""
            lines.append(
                f'<polyline points="{points}" fill="none" stroke="{style["color"]}" '
                f'stroke-width="{_fmt(style["width"])}"{dash}/>'
            )
        elif kind == "polygon":
            points = " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in data)
            lines.append(
                f'<polygon points="{points}" fill="{style["fill"]}" '
                f'stroke="{style["stroke"]}" stroke-width="{_fmt(style["width"])}"/>'
            )
        elif kind == "rect":
            lines.append(
                f'<rect x="{_fmt(data[0])}" y="{_fmt(data[1])}" '
                f'width="{_fmt(data[2])}" height="{_fmt(data[3])}" '
                f'fill="{style["fill"]}" stroke="{style["stroke"]}" '
                f'stroke-width="{_fmt(style["width"])}"/>'
            )
        elif kind == "circle":
            lines.append(
                f'<circle cx="{_fmt(data[0])}" cy="{_fmt(data[1])}" r="{_fmt(data[2])}" '
                f'fill="{style["fill"]}" stroke="{style["stroke"]}" '
                f'stroke-width="{_fmt(style["width"])}"/>'
            )
        elif kind == "text":
            anchor = {"start": "start", "middle": "middle", "end": "end"}[style["anchor"]]
            lines.append(
                f'<text x="{_fmt(data[0])}" y="{_fmt(data[1])}" '
                f'font-size="{style["size"]}" text-anchor="{anchor}" '
                f'fill="{style["color"]}" stroke="none">{escape(data[2])}</text>'
            )
        else:
            raise ValueError(f"unknown scene primitive: {kind}")
    lines.append("</g></svg>")
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=32)
def _pil_font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.truetype("arial.ttf", size)
        except OSError:
            try:
                return ImageFont.load_default(size=size)
            except TypeError:
                return ImageFont.load_default()


def _pil_color(value: str) -> tuple[int, int, int]:
    from PIL import ImageColor

    return ImageColor.getrgb(value)


def _dashed_line(draw, start, end, *, fill, width, dash):
    x0, y0 = start
    x1, y1 = end
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        return
    on, off = (float(value) for value in dash.split())
    position = 0.0
    while position < length:
        segment_end = min(length, position + on)
        draw.line(
            (
                x0 + (x1 - x0) * position / length,
                y0 + (y1 - y0) * position / length,
                x0 + (x1 - x0) * segment_end / length,
                y0 + (y1 - y0) * segment_end / length,
            ),
            fill=fill,
            width=width,
        )
        position += on + off


def _png_scene(elements: Sequence[tuple[Any, ...]]) -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for kind, data, style in elements:
        if kind == "text":
            color = _pil_color(style["color"])
            width = 1
        elif kind in {"polygon", "rect", "circle"}:
            color = _pil_color(style["stroke"])
            width = max(1, int(round(float(style["width"]))))
        else:
            color = _pil_color(style["color"])
            width = max(1, int(round(float(style["width"]))))
        if kind == "line":
            if style.get("dash"):
                _dashed_line(
                    draw,
                    (data[0], data[1]),
                    (data[2], data[3]),
                    fill=color,
                    width=width,
                    dash=style["dash"],
                )
            else:
                draw.line((data[0], data[1], data[2], data[3]), fill=color, width=width)
        elif kind == "polyline":
            points = [(x, y) for x, y in data]
            if style.get("dash"):
                for start, end in zip(points, points[1:], strict=False):
                    _dashed_line(
                        draw,
                        start,
                        end,
                        fill=color,
                        width=width,
                        dash=style["dash"],
                    )
            else:
                draw.line(points, fill=color, width=width, joint="curve")
        elif kind == "polygon":
            points = [(x, y) for x, y in data]
            fill = None if style["fill"] == "none" else _pil_color(style["fill"])
            draw.polygon(points, fill=fill)
            if style["stroke"] != "none":
                draw.line([*points, points[0]], fill=_pil_color(style["stroke"]), width=width)
        elif kind == "rect":
            fill = None if style["fill"] == "none" else _pil_color(style["fill"])
            draw.rectangle(
                (data[0], data[1], data[0] + data[2], data[1] + data[3]),
                fill=fill,
                outline=color,
                width=width,
            )
        elif kind == "circle":
            fill = None if style["fill"] == "none" else _pil_color(style["fill"])
            cx, cy, radius = data
            draw.ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius),
                fill=fill,
                outline=color,
                width=width,
            )
        elif kind == "text":
            font = _pil_font(int(style["size"]))
            anchor = {"start": "lm", "middle": "mm", "end": "rm"}[style["anchor"]]
            draw.text(
                (data[0], data[1]),
                data[2],
                font=font,
                fill=color,
                anchor=anchor,
            )
        else:
            raise ValueError(f"unknown scene primitive: {kind}")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False, compress_level=6)
    return buffer.getvalue()


def render_diagram_svg(spec: Mapping[str, Any]) -> str:
    """Render a supported problem specification as deterministic SVG text."""

    return _svg_scene(_scene_for(spec))


def render_diagram_png(spec: Mapping[str, Any]) -> bytes:
    """Render a supported problem specification as deterministic PNG bytes."""

    return _png_scene(_scene_for(spec))


def render_diagram(spec: Mapping[str, Any], fmt: str = "svg") -> str | bytes:
    """Render a diagram as ``svg`` (default) or ``png``."""

    if fmt == "svg":
        return render_diagram_svg(spec)
    if fmt == "png":
        return render_diagram_png(spec)
    raise ValueError("diagram format must be 'svg' or 'png'")


__all__ = [
    "render_diagram",
    "render_diagram_png",
    "render_diagram_svg",
    "supported_diagram_task_types",
    "supports_diagram",
]
