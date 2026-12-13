"""Orthographic Metal rendering for mask checks and GLB comparisons."""

import struct
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..views import normals, rotation, unit


@contextmanager
def renderer(size):
    if not 16 <= size <= 2048:
        raise ValueError("Render size must be between 16 and 2048")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "geometry"
        subprocess.run(
            ["swiftc", Path(__file__).with_name("Geometry.swift"), "-o", exe],
            check=True,
        )
        with subprocess.Popen(
            [exe, str(size)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as process:
            try:
                yield lambda mesh, angle: render(process, mesh, angle, size)
            finally:
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("Metal rendering failed")


def render(process, mesh, angle, size):
    matrix = rotation(angle).T
    data = np.hstack(
        (mesh.vertices @ matrix, normals(mesh.vertices, mesh.faces) @ matrix)
    )
    double = mesh.face_attributes["double_sided"]
    faces = mesh.faces
    single_count = int(len(faces) - double.sum())
    if 0 < single_count < len(faces):
        faces = np.concatenate((faces[~double], faces[double]))
    process.stdin.write(struct.pack("<III", len(data), faces.size, single_count * 3))
    process.stdin.write(data.astype("<f4").tobytes())
    process.stdin.write(faces.astype("<u4").tobytes())
    process.stdin.flush()
    raw = process.stdout.read(size * size * 16)
    if len(raw) != size * size * 16:
        raise RuntimeError("Metal renderer failed")
    rgba = np.frombuffer(raw, "<f4").reshape(size, size, 4).astype(float)
    z = rgba[:, :, 3]
    z[z == -10] = -np.inf
    return z * (size / 2), unit(rgba[:, :, :3])
