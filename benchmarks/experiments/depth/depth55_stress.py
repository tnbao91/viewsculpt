"""Cross-generator checks for light-based depth and negative controls without a divider."""

from types import SimpleNamespace

import numpy as np
from caps52_cases import solid
from caps52_normals import weighted
from depth55 import root
from depth55_cast import rgba
from edge49_review import save

from viewsculpt import Mesh
from viewsculpt.shadow_depth import fit, infer

rng = np.random.default_rng(55091)
rows = []
for i in range(48):
    w, h = rng.integers(65, 79), rng.integers(54, 66)
    x, y = rng.integers(-4, 5, 2)
    a, b = w - rng.integers(18, 26), h - rng.integers(16, 24)
    depth = int(rng.integers(8, 21))
    az, el = rng.uniform(12, 39), rng.uniform(31, 55)
    if i % 2:
        az = 180 - az
    r = rng.integers(4, 10)
    shell = solid(0, 0, w, h, -20, 20, r, r, 11)
    shell -= solid(x, y, a, b, 20 - depth, 32, 3, 2, 6)
    if i < 32:
        shell += solid(
            x + rng.integers(-10, 11),
            y,
            rng.integers(4, 9),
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
    for norm, N in [("area", None), ("angle", weighted(m)), ("face", None)]:
        front = rgba(
            flat if norm == "face" else m,
            "front",
            az,
            el,
            0.4 if i % 3 == 0 else 0.0,
            N,
        )
        if i == 1:
            from PIL import Image

            Image.fromarray(front).save(root / f"stress-{norm}.png")
        top = SimpleNamespace(mask=np.isfinite(m.render("top", 192)[0]))
        for gamma in (1.0, 2.2):
            v = SimpleNamespace(
                rgb=255 * (front[:, :, :3] / 255) ** (1 / gamma),
                mask=front[:, :, 3] > 0,
            )
            estimate = None
            status = "no reading"
            try:
                estimate = float(infer(v.rgb.mean(2), v.mask)[0])
                status = "depth only"
                fit([v, top])
                status = "fit"
            except (ValueError, IndexError) as e:
                if estimate is None:
                    status = str(e)
                pass
            rows.append(
                dict(
                    id=i,
                    norm=norm,
                    rib=i < 32,
                    gamma=gamma,
                    true=depth,
                    pred=estimate,
                    status=status,
                    az=az,
                    el=el,
                )
            )
save(root / "stress.csv", rows)
