from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Dict, List, Sequence, Tuple

from .mesh import Mesh

Vector = Tuple[float, float, float]


@dataclass(frozen=True)
class WatermarkConfig:
    """Configuration for interval-pair vertex-index watermarking.

    ``repeats`` applies a repetition code: each payload bit is embedded in several
    independent adjacent interval pairs and decoded by majority vote.
    """

    repeats: int = 5
    min_vertices_per_interval: int = 1
    power_iterations: int = 64


def embed_watermark(mesh: Mesh, bits: str, config: WatermarkConfig | None = None) -> Mesh:
    """Return a geometry-identical mesh whose vertex order encodes ``bits``.

    For each adjacent interval pair, bit 0 means the first interval must contain
    lower vertex indices than the second interval; bit 1 means the reverse.  When
    a pair violates the rule, the implementation reassigns the sorted vertex
    labels inside that pair, then rewrites every face index consistently.
    """

    cfg = config or WatermarkConfig()
    payload = _validate_bits(bits)
    _validate_mesh_capacity(mesh, payload, cfg)

    axis, center = stable_axis(mesh.vertices, cfg.power_iterations)
    projections = [_dot(_sub(vertex, center), axis) for vertex in mesh.vertices]
    pair_count = len(payload) * cfg.repeats
    interval_count = pair_count * 2
    bins = assign_intervals(projections, interval_count)

    new_label_for_old: Dict[int, int] = {idx: idx for idx in range(len(mesh.vertices))}

    for pair_number in range(pair_count):
        desired_bit = payload[pair_number // cfg.repeats]
        left = bins[2 * pair_number]
        right = bins[2 * pair_number + 1]
        if len(left) < cfg.min_vertices_per_interval or len(right) < cfg.min_vertices_per_interval:
            continue

        union = sorted(left + right)
        if desired_bit == "0":
            left_labels = union[: len(left)]
            right_labels = union[len(left) :]
        else:
            right_labels = union[: len(right)]
            left_labels = union[len(right) :]

        for old, label in zip(sorted(left), left_labels):
            new_label_for_old[old] = label
        for old, label in zip(sorted(right), right_labels):
            new_label_for_old[old] = label

    new_vertices: List[Vector] = [(0.0, 0.0, 0.0)] * len(mesh.vertices)
    for old_index, vertex in enumerate(mesh.vertices):
        new_vertices[new_label_for_old[old_index]] = vertex

    new_faces = [[new_label_for_old[index] for index in face] for face in mesh.faces]
    return Mesh(
        vertices=new_vertices,
        faces=new_faces,
        source_format=mesh.source_format,
        obj_face_suffixes=(
            [list(face) for face in mesh.obj_face_suffixes]
            if mesh.obj_face_suffixes is not None
            else None
        ),
    )


def extract_watermark(mesh: Mesh, bit_count: int, config: WatermarkConfig | None = None) -> str:
    """Extract a watermark bit string from a possibly attacked mesh."""

    cfg = config or WatermarkConfig()
    if bit_count <= 0:
        raise ValueError("bit_count must be positive")
    _validate_mesh_capacity(mesh, "0" * bit_count, cfg, allow_sparse=True)

    axis, center = stable_axis(mesh.vertices, cfg.power_iterations)
    projections = [_dot(_sub(vertex, center), axis) for vertex in mesh.vertices]
    pair_count = bit_count * cfg.repeats
    interval_count = pair_count * 2
    bins = assign_intervals(projections, interval_count)

    votes: List[List[str]] = [[] for _ in range(bit_count)]
    for pair_number in range(pair_count):
        left = bins[2 * pair_number]
        right = bins[2 * pair_number + 1]
        if len(left) < cfg.min_vertices_per_interval or len(right) < cfg.min_vertices_per_interval:
            continue
        bit = "0" if _mean(left) < _mean(right) else "1"
        votes[pair_number // cfg.repeats].append(bit)

    decoded = []
    for bit_votes in votes:
        if not bit_votes:
            decoded.append("?")
        else:
            decoded.append("1" if bit_votes.count("1") > bit_votes.count("0") else "0")
    return "".join(decoded)


def bit_error_rate(expected: str, observed: str) -> float:
    expected = _validate_bits(expected)
    if len(expected) != len(observed):
        raise ValueError("expected and observed must have the same length")
    errors = sum(1 for a, b in zip(expected, observed) if a != b)
    return errors / len(expected)


def stable_axis(vertices: Sequence[Vector], power_iterations: int = 64) -> Tuple[Vector, Vector]:
    """Find a repeatable principal axis using covariance power iteration.

    The axis direction is made deterministic by the third central moment along
    the axis.  If the model is too symmetric for that test, the largest absolute
    component is forced positive.
    """

    if len(vertices) < 3:
        raise ValueError("At least three vertices are required")
    center = _mean_vertex(vertices)
    covariance = [[0.0, 0.0, 0.0] for _ in range(3)]
    for vertex in vertices:
        shifted = _sub(vertex, center)
        for row in range(3):
            for col in range(3):
                covariance[row][col] += shifted[row] * shifted[col]
    scale = 1.0 / len(vertices)
    covariance = [[value * scale for value in row] for row in covariance]

    axis = (1.0, 0.61803398875, 0.38196601125)
    axis = _normalize(axis)
    for _ in range(power_iterations):
        axis = _normalize(
            (
                covariance[0][0] * axis[0] + covariance[0][1] * axis[1] + covariance[0][2] * axis[2],
                covariance[1][0] * axis[0] + covariance[1][1] * axis[1] + covariance[1][2] * axis[2],
                covariance[2][0] * axis[0] + covariance[2][1] * axis[1] + covariance[2][2] * axis[2],
            )
        )

    skew = sum(_dot(_sub(vertex, center), axis) ** 3 for vertex in vertices)
    if abs(skew) > 1e-12:
        if skew < 0:
            axis = _scale(axis, -1.0)
    else:
        largest_component = max(range(3), key=lambda idx: abs(axis[idx]))
        if axis[largest_component] < 0:
            axis = _scale(axis, -1.0)
    return axis, center


def assign_intervals(values: Sequence[float], interval_count: int) -> List[List[int]]:
    """Assign projection ranks to equal-population axial intervals.

    Rank intervals are more robust than fixed-width intervals for watermark
    synchronization because similarity transforms and mild smoothing/noise preserve
    most axial order statistics even when the absolute projection range changes.
    """

    if interval_count <= 0:
        raise ValueError("interval_count must be positive")
    if max(values) - min(values) < 1e-15:
        raise ValueError("Degenerate projections; cannot divide vertices into axial intervals")
    bins: List[List[int]] = [[] for _ in range(interval_count)]
    ranked = sorted(range(len(values)), key=lambda idx: (values[idx], idx))
    total = len(ranked)
    for rank, vertex_index in enumerate(ranked):
        interval = min(interval_count - 1, rank * interval_count // total)
        bins[interval].append(vertex_index)
    return bins


def _validate_bits(bits: str) -> str:
    if not bits or any(bit not in "01" for bit in bits):
        raise ValueError("bits must be a non-empty string containing only 0 and 1")
    return bits


def _validate_mesh_capacity(
    mesh: Mesh,
    bits: str,
    cfg: WatermarkConfig,
    allow_sparse: bool = False,
) -> None:
    if cfg.repeats <= 0:
        raise ValueError("repeats must be positive")
    if len(mesh.vertices) < 3:
        raise ValueError("mesh must contain at least three vertices")
    interval_count = len(bits) * cfg.repeats * 2
    if not allow_sparse and len(mesh.vertices) < interval_count * cfg.min_vertices_per_interval:
        raise ValueError(
            "not enough vertices for the requested payload/repetition settings: "
            f"need at least {interval_count * cfg.min_vertices_per_interval}, got {len(mesh.vertices)}"
        )


def _mean(values: Sequence[int]) -> float:
    return sum(values) / len(values)


def _mean_vertex(vertices: Sequence[Vector]) -> Vector:
    inv = 1.0 / len(vertices)
    return (
        sum(vertex[0] for vertex in vertices) * inv,
        sum(vertex[1] for vertex in vertices) * inv,
        sum(vertex[2] for vertex in vertices) * inv,
    )


def _dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a: Vector, b: Vector) -> Vector:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vector, scalar: float) -> Vector:
    return (a[0] * scalar, a[1] * scalar, a[2] * scalar)


def _normalize(a: Vector) -> Vector:
    length = sqrt(_dot(a, a))
    if length < 1e-15:
        return (1.0, 0.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)
