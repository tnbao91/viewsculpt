"""Triangle geometry, CPU orthographic z-buffer, GLB round trip."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from ..inputs.images import ROT, unit


def normals(v, f):
    a, b, c = v[f.T]
    cross = np.cross(b - a, c - a)
    return unit(
        np.stack(
            [
                np.bincount(f.ravel(), np.repeat(d, 3), minlength=len(v))
                for d in cross.T
            ],
            1,
        )
    )


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray | None = None

    def save(self, path, *, unlit=False, flat=False, srgb=False):
        import trimesh

        if flat:
            ids = self.faces.ravel()
            split = Mesh(
                self.vertices[ids],
                np.arange(ids.size).reshape(-1, 3),
                None if self.colors is None else self.colors[ids],
            )
            return split.save(path, unlit=unlit, srgb=srgb)
        obj = trimesh.Trimesh(
            vertices=self.vertices,
            faces=self.faces,
            vertex_normals=normals(self.vertices, self.faces),
            vertex_colors=self.colors,
            process=False,
        )
        if unlit or srgb:
            from .unlit import export

            if self.colors is None:
                raise ValueError("Unlit export requires vertex colors")
            data = export(obj, unlit=unlit)
        else:
            data = obj.export(file_type="glb")
        Path(path).write_bytes(data)

    @classmethod
    def load(cls, path):
        import trimesh

        from .unlit import colors

        obj = trimesh.load(str(path), force="mesh", process=False)
        return cls(
            np.array(obj.vertices),
            np.array(obj.faces),
            colors(obj, path),
        )

    def render(self, angle="front", size=320):
        return render(self.vertices * (size / 2), self.faces, rotation(angle), size)


def rotation(angle):
    if isinstance(angle, str):
        return ROT[angle]
    a = np.deg2rad(angle)
    return np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])


@njit(cache=True)
def raster(p, f, N, n):
    z = np.full((n, n), -np.inf)
    normal = np.zeros((n, n, 3))
    mid = (n - 1) * 0.5
    for a, b, c in f:
        x = p[a, 0] + mid
        y = mid - p[a, 1]
        u = p[b, 0] - p[a, 0]
        v = p[a, 1] - p[b, 1]
        w = p[c, 0] - p[a, 0]
        h = p[a, 1] - p[c, 1]
        det = u * h - v * w
        if det >= -1e-12:
            continue
        for j in range(
            max(0, int(np.ceil(y + min(0.0, v, h)))),
            min(n, int(np.floor(y + max(0.0, v, h))) + 1),
        ):
            for i in range(
                max(0, int(np.ceil(x + min(0.0, u, w)))),
                min(n, int(np.floor(x + max(0.0, u, w))) + 1),
            ):
                s = ((i - x) * h - (j - y) * w) / det
                t = ((j - y) * u - (i - x) * v) / det
                if s < -1e-8 or t < -1e-8 or s + t > 1.00000001:
                    continue
                d = (1 - s - t) * p[a, 2] + s * p[b, 2] + t * p[c, 2]
                if d > z[j, i]:
                    z[j, i] = d
                    for k in range(3):
                        normal[j, i, k] = (
                            (1 - s - t) * N[a, k] + s * N[b, k] + t * N[c, k]
                        )
    return z, normal


def render(v, f, R, n, N=None):
    N = normals(v, f) if N is None else N
    z, p = raster(v @ R.T, f, N @ R.T, n)
    return z, unit(p)
