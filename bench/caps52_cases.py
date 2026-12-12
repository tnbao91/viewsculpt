"""Independent controller panels built by lofting analytic fillets, without voxel sampling."""

import manifold3d as md
import numpy as np
from caps52_run import root
from keys51_run import names
from PIL import Image

from viewsculpt import Mesh

cases = {"loft": [4, 6, 8], "short": [3, 3, 4], "tall": [7, 8, 9], "deck": [4, 7, 6]}


def solid(x, y, w, h, z0, z1, rb, rt, r):
    rings = []
    for a in np.linspace(0, np.pi / 2, 9):
        rings.append((z0 + rb * (1 - np.cos(a)), rb * (1 - np.sin(a))))
    for a in np.linspace(0, np.pi / 2, 9):
        rings.append((z1 - rt * (1 - np.sin(a)), rt * (1 - np.cos(a))))
    rows = []
    for z, dr in rings:
        ring = []
        for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
            a = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 10)
            ring.extend(
                zip(
                    x + sx * (w - r) + (r - dr) * np.cos(a),
                    y + sy * (h - r) + (r - dr) * np.sin(a),
                    np.full(len(a), z),
                )
            )
        rows.append(ring)
    v = np.array(rows).reshape(-1, 3)
    n = len(rows[0])
    faces = []
    for j in range(len(rows) - 1):
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            faces.extend([[a, b, b + n], [a, b + n, a + n]])
    for i in range(1, n - 1):
        faces.extend([[0, i + 1, i], [len(v) - n, len(v) - n + i, len(v) - n + i + 1]])
    shape = md.Manifold(md.Mesh(v.astype("f"), np.array(faces, dtype="I")))
    assert shape.status() == md.Error.NoError
    return shape


def create(t):
    shell = solid(0, 0, 74, 57, -20, 22, 6, 7, 12)
    floor = 22 if t == "deck" else 12
    if t != "deck":
        shell -= solid(-3, 7, 54, 32, floor, 34, 4, 2, 6)
    for i, height in enumerate(cases[t]):
        shell += solid(
            -35 + i * 32,
            7,
            10,
            14,
            floor - 6,
            floor + height,
            2,
            min(3.2, height - 0.5),
            4,
        )
    shell += solid(51, -37, 9, 7, 19, 27, 1, 2, 3)
    assert shell.status() == md.Error.NoError
    obj = shell.to_mesh()
    mesh = Mesh(
        np.array(obj.vert_properties[:, :3], float) / 96, np.array(obj.tri_verts, int)
    )
    return mesh


if __name__ == "__main__":
    for t in cases:
        m = create(t)
        path = root / t
        path.mkdir(exist_ok=True)
        m.save(path / "target.glb")
        for k in names:
            z, p = m.render(k, 192)
            shade = 72 + 115 * np.maximum(0, p @ [-0.57, 0.58, 0.60]) + 23 * p[:, :, 2]
            rgb = np.stack([shade * 0.99, shade, shade * 1.04], 2)
            Image.fromarray(
                np.dstack([rgb, np.isfinite(z) * 255]).astype("uint8")
            ).save(path / f"{k}.png")
        print(t, len(m.faces), flush=True)
