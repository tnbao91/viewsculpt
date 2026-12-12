"""Test standalone API on unseen analytic lofts including zero and two ribs."""

import sys

import numpy as np
from caps52_cases import solid
from depth55 import names, root
from depth55_cast import rgba
from edge49_review import save
from transfer_review import samples

from viewsculpt import Mesh
from viewsculpt.metrics import score
from viewsculpt.shadow_depth import reconstruct_panel

rng = np.random.default_rng(int(sys.argv[1]))
rows = []
out = root / sys.argv[1]
out.mkdir(exist_ok=True)
for i in range(40):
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
    offsets = [rng.integers(-10, 11)] if i < 24 else ([] if i < 32 else [-17, 17])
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
    if "preview" in sys.argv:
        from PIL import Image

        m.save(out / f"{i}-ref.glb")
        Image.fromarray(images["front"]).save(out / f"{i}.png")
        continue
    row = dict(
        id=i,
        count=len(offsets),
        depth=depth,
        pred=None,
        detected=None,
        offset=None,
        status="accepted",
        novel=None,
    )
    try:
        mesh, report = reconstruct_panel(images)
        mesh.save(out / f"{i}.glb")
        obj = Mesh.load(out / f"{i}.glb")
        row["pred"] = report["depth"]
        row["offset"] = report["sampling_offset"]
        row["detected"] = len(report["dividers"])
        ref = dict(samples(m))
        row["novel"] = np.mean(
            [score(ref[k], v)["depth_mae"] for k, v in samples(obj) if k not in names]
        )
    except ValueError as e:
        row["status"] = str(e)
    rows.append(row)
    print(i, row["status"], row["novel"], flush=True)
if rows:
    save(out / "scores.csv", rows)
