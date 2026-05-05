from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

Vector = Tuple[float, float, float]


@dataclass
class Mesh:
    """A small mesh container.

    Vertices are zero-based in memory.  Face entries are zero-based vertex indices.
    OBJ texture/normal suffixes are preserved when possible.
    """

    vertices: List[Vector]
    faces: List[List[int]]
    source_format: str = "obj"
    obj_face_suffixes: List[List[str]] | None = None

    def copy(self) -> "Mesh":
        return Mesh(
            vertices=list(self.vertices),
            faces=[list(face) for face in self.faces],
            source_format=self.source_format,
            obj_face_suffixes=(
                [list(face) for face in self.obj_face_suffixes]
                if self.obj_face_suffixes is not None
                else None
            ),
        )


def load_mesh(path: str | Path) -> Mesh:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".obj":
        return _load_obj(path)
    if suffix == ".ply":
        return _load_ascii_ply(path)
    raise ValueError(f"Unsupported mesh format {suffix!r}; expected .obj or ASCII .ply")


def save_mesh(mesh: Mesh, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".obj":
        _save_obj(mesh, path)
        return
    if suffix == ".ply":
        _save_ascii_ply(mesh, path)
        return
    raise ValueError(f"Unsupported mesh format {suffix!r}; expected .obj or .ply")


def _load_obj(path: Path) -> Mesh:
    vertices: List[Vector] = []
    faces: List[List[int]] = []
    suffixes: List[List[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif parts[0] == "f" and len(parts) >= 4:
                face: List[int] = []
                face_suffix: List[str] = []
                for token in parts[1:]:
                    head, sep, tail = token.partition("/")
                    raw_index = int(head)
                    if raw_index < 0:
                        idx = len(vertices) + raw_index
                    else:
                        idx = raw_index - 1
                    face.append(idx)
                    face_suffix.append(sep + tail if sep else "")
                faces.append(face)
                suffixes.append(face_suffix)
    return Mesh(vertices=vertices, faces=faces, source_format="obj", obj_face_suffixes=suffixes)


def _save_obj(mesh: Mesh, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# written by watermark3d\n")
        for x, y, z in mesh.vertices:
            handle.write(f"v {x:.12g} {y:.12g} {z:.12g}\n")
        for face_number, face in enumerate(mesh.faces):
            suffixes: Sequence[str] = []
            if mesh.obj_face_suffixes and face_number < len(mesh.obj_face_suffixes):
                suffixes = mesh.obj_face_suffixes[face_number]
            tokens = []
            for local_number, idx in enumerate(face):
                suffix = suffixes[local_number] if local_number < len(suffixes) else ""
                tokens.append(f"{idx + 1}{suffix}")
            handle.write("f " + " ".join(tokens) + "\n")


def _load_ascii_ply(path: Path) -> Mesh:
    with path.open("r", encoding="utf-8") as handle:
        header: List[str] = []
        for line in handle:
            header.append(line.rstrip("\n"))
            if line.strip() == "end_header":
                break
        if not header or header[0].strip() != "ply" or "format ascii" not in "\n".join(header):
            raise ValueError("Only ASCII PLY files are supported")
        vertex_count = 0
        face_count = 0
        for line in header:
            parts = line.split()
            if len(parts) == 3 and parts[:2] == ["element", "vertex"]:
                vertex_count = int(parts[2])
            elif len(parts) == 3 and parts[:2] == ["element", "face"]:
                face_count = int(parts[2])
        vertices = []
        for _ in range(vertex_count):
            parts = handle.readline().split()
            vertices.append((float(parts[0]), float(parts[1]), float(parts[2])))
        faces = []
        for _ in range(face_count):
            parts = handle.readline().split()
            count = int(parts[0])
            faces.append([int(value) for value in parts[1 : 1 + count]])
    return Mesh(vertices=vertices, faces=faces, source_format="ply")


def _save_ascii_ply(mesh: Mesh, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(mesh.vertices)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write(f"element face {len(mesh.faces)}\n")
        handle.write("property list uchar int vertex_indices\nend_header\n")
        for x, y, z in mesh.vertices:
            handle.write(f"{x:.12g} {y:.12g} {z:.12g}\n")
        for face in mesh.faces:
            handle.write(f"{len(face)} " + " ".join(str(idx) for idx in face) + "\n")
