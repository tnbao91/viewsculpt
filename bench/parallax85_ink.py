import json
import sys

import numpy as np
from stereo84_blind import release, views

from viewsculpt.images import View
from viewsculpt.mesh import Mesh
from viewsculpt.round_profile import matrix, proposals
from viewsculpt.stereo_relief import raised

results = {}
for t in ["Label", "Decal", "Mark", "InkB"]:
    path = release.parent / t
    vs = views(path)
    _, _, p, *_ = next(proposals([View(v.name, v.rgb * 0, v.mask) for v in vs]))
    y, x = np.indices((192, 192))
    m = Mesh.load(path / "truth.glb")
    data = []
    for v in vs:
        z, n = m.render(v.name, 192)
        local = (
            np.stack([x - 95.5, 95.5 - y, np.where(v.mask, z, 0)], -1) @ v.R - p[:3]
        ) @ matrix(*p[7:])
        data.append((local[:, :, 0], local[:, :, 1], local[:, :, 2] > p[5] + p[6] - 1))
    rng = np.random.default_rng(int(sys.argv[2]))
    counts = 0
    for i in range(128):
        w, h, edge = rng.uniform([30, 16, 2], [48, 27, 12])
        shades = rng.integers(35, 221, 5)
        images = []
        for v, (u, q, visible) in zip(vs, data):
            patch = (abs(u) < w) & (abs(q) < h) & visible
            col = np.full(u.shape, 150.0)
            col[patch] = shades[0]
            for side, axis in enumerate([u, -u, q, -q]):
                dist = np.clip(((w if side < 2 else h) - axis) / edge, 0, 1)
                sel = patch & (dist < 1)
                col[sel] = shades[side + 1] * (1 - dist[sel]) + shades[0] * dist[sel]
            images.append(
                View(
                    v.name, np.repeat(col[..., None], 3, axis=2).astype("uint8"), v.mask
                )
            )
        counts += int(raised(p, images) is not None)
    results[t] = counts
print(results)
(
    release.parent.parent
    / "parallax85"
    / "release"
    / (sys.argv[1] + sys.argv[2] + "_ink.json")
).write_text(json.dumps(results))
