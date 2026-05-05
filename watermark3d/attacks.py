from __future__ import annotations

import math
import random
from typing import Dict, List, Set

from .mesh import Mesh


def affine_transform(mesh: Mesh) -> Mesh:
    """Apply a deterministic similarity transform plus translation."""

    angle = math.radians(31.0)
    ca, sa = math.cos(angle), math.sin(angle)
    scale = 1.17
    transformed = []
    for x, y, z in mesh.vertices:
        rx = ca * x - sa * y
        ry = sa * x + ca * y
        rz = z
        transformed.append((scale * rx + 0.4, scale * ry - 0.2, scale * rz + 0.8))
    return Mesh(transformed, [list(face) for face in mesh.faces], mesh.source_format, mesh.obj_face_suffixes)


def add_noise(mesh: Mesh, strength: float = 0.001, seed: int = 7) -> Mesh:
    rng = random.Random(seed)
    diagonal = _bbox_diagonal(mesh)
    noisy = []
    for x, y, z in mesh.vertices:
        noisy.append(
            (
                x + rng.uniform(-strength, strength) * diagonal,
                y + rng.uniform(-strength, strength) * diagonal,
                z + rng.uniform(-strength, strength) * diagonal,
            )
        )
    return Mesh(noisy, [list(face) for face in mesh.faces], mesh.source_format, mesh.obj_face_suffixes)


def laplacian_smooth(mesh: Mesh, iterations: int = 2, lam: float = 0.25) -> Mesh:
    neighbors: List[Set[int]] = [set() for _ in mesh.vertices]
    for face in mesh.faces:
        for i, current in enumerate(face):
            previous = face[i - 1]
            following = face[(i + 1) % len(face)]
            neighbors[current].add(previous)
            neighbors[current].add(following)
    vertices = list(mesh.vertices)
    for _ in range(iterations):
        updated = list(vertices)
        for idx, vertex_neighbors in enumerate(neighbors):
            if not vertex_neighbors:
                continue
            inv = 1.0 / len(vertex_neighbors)
            avg = (
                sum(vertices[j][0] for j in vertex_neighbors) * inv,
                sum(vertices[j][1] for j in vertex_neighbors) * inv,
                sum(vertices[j][2] for j in vertex_neighbors) * inv,
            )
            x, y, z = vertices[idx]
            updated[idx] = (
                x * (1.0 - lam) + avg[0] * lam,
                y * (1.0 - lam) + avg[1] * lam,
                z * (1.0 - lam) + avg[2] * lam,
            )
        vertices = updated
    return Mesh(vertices, [list(face) for face in mesh.faces], mesh.source_format, mesh.obj_face_suffixes)


def vertex_decimate(mesh: Mesh, keep_ratio: float = 0.85) -> Mesh:
    """A simple order-preserving simplifier for robustness testing."""

    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be in (0, 1]")
    keep_count = max(3, int(len(mesh.vertices) * keep_ratio))
    keep = set(round(i * (len(mesh.vertices) - 1) / (keep_count - 1)) for i in range(keep_count))
    mapping: Dict[int, int] = {}
    vertices = []
    for old_index, vertex in enumerate(mesh.vertices):
        if old_index in keep:
            mapping[old_index] = len(vertices)
            vertices.append(vertex)
    faces = []
    suffixes = []
    for face_index, face in enumerate(mesh.faces):
        if all(index in mapping for index in face) and len(set(face)) == len(face):
            faces.append([mapping[index] for index in face])
            if mesh.obj_face_suffixes and face_index < len(mesh.obj_face_suffixes):
                suffixes.append(list(mesh.obj_face_suffixes[face_index]))
    return Mesh(vertices, faces, mesh.source_format, suffixes if mesh.obj_face_suffixes is not None else None)


def _bbox_diagonal(mesh: Mesh) -> float:
    xs = [v[0] for v in mesh.vertices]
    ys = [v[1] for v in mesh.vertices]
    zs = [v[2] for v in mesh.vertices]
    return math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
