"""Vary exposure independently of geometry and directional lighting."""

import sys

import numpy as np
from caps52_cases import solid
from depth55 import names, root
from depth55_cast import rgba
from edge49_review import save

from viewsculpt import Mesh

seed = int(sys.argv[1])
rng = np.random.default_rng(seed)
photo = np.random.default_rng(seed + 10)
root = root.parent / "gamma56"

rows = []
out = root / sys.argv[1]
out.mkdir(exist_ok=True)
for i in range(80):
    w, h = rng.integers(65, 78), rng.integers(52, 69)
    x, y = rng.integers(-4, 5, 2)
    a, b = w - rng.integers(18, 26), h - rng.integers(16, 24)
    depth = int(rng.integers(8, 21))
    az, el = rng.uniform(12, 39), rng.uniform(31, 55)
    if i % 2:
        az = 180 - az
    r = rng.integers(5, 10)
    shell = solid(0, 0, w, h, -20, 20, r, r, r + 0.05)
    shell -= solid(x, y, a, b, 20 - depth, 32, 3, 2, 6)
    offsets = (
        [rng.integers(-10, 11)] if i % 40 < 24 else ([] if i % 40 < 32 else [-17, 17])
    )
    for dx in offsets:
        shell += solid(
            x + dx,
            y,
            rng.integers(4, 8),
            b - 10,
            16 - depth,
            20 - depth + rng.integers(4, depth - 1),
            2,
            2,
            3,
        )
    data = shell.to_mesh()
    m = Mesh(
        np.asarray(data.vert_properties[:, :3], float) / 96,
        np.asarray(data.tri_verts, int),
    )
    triangles = m.vertices[m.faces].reshape(-1, 3)
    flat = Mesh(triangles, np.arange(len(triangles)).reshape(-1, 3))
    images = {k: rgba(flat, k, az, el, 0.3 if i % 3 == 0 else 0.0) for k in names}
    ambient = photo.uniform(20, 90)
    power = photo.uniform(120, min(255 - ambient, 200))
    path = out / str(i)
    path.mkdir(exist_ok=True)
    from PIL import Image

    for k, img in images.items():
        rgb = ambient + (img[:, :, :3].astype(float) - 55) * (power / 171)
        img[:, :, :3] = np.rint(rgb.clip(0, 255)).astype("uint8")
        Image.fromarray(img).save(path / f"{k}.png")
    m.save(path / "ref.glb")
    rows.append(
        dict(
            id=i,
            depth=depth,
            count=len(offsets),
            ambient=ambient,
            power=power,
            az=az,
            el=el,
        )
    )
save(out / "truth.csv", rows)
