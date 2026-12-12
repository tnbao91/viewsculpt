"""Render identical analytic panels with angle-weighted vertex normals."""

import numpy as np
from caps52_run import dst, extra, images, names, root, truth
from edge49_review import save
from PIL import Image

from viewsculpt.cap_profile import solve
from viewsculpt.images import unit
from viewsculpt.keybed import edges
from viewsculpt.mesh import render, rotation


def weighted(m):
    v = m.vertices
    f = m.faces
    a, b, c = v[f.T]
    normal = unit(np.cross(b - a, c - a))
    acc = np.zeros_like(v)
    for i in range(3):
        a, b, c = v[np.roll(f, -i, axis=1).T]
        angle = np.arccos(np.clip((unit(b - a) * unit(c - a)).sum(1), -1, 1))
        np.add.at(acc, f[:, i], normal * angle[:, None])
    return unit(acc)


def rerender(t):
    m = truth(t)
    N = weighted(m)
    folder = root / ("angle-" + t)
    folder.mkdir(exist_ok=True)
    for k in names:
        z, n = render(m.vertices * 96, m.faces, rotation(k), 192, N)
        shade = 72 + 115 * np.maximum(0, n @ [-0.57, 0.58, 0.60]) + 23 * n[:, :, 2]
        rgb = shade[:, :, None] * [0.99, 1, 1.04]
        Image.fromarray(np.dstack([rgb, np.isfinite(z) * 255]).astype("uint8")).save(
            folder / f"{k}.png"
        )
    return folder


if __name__ == "__main__":
    rows = []
    for t in extra:
        folder = rerender(t)
        for source, path in [
            ("area", images(t)["front"]),
            ("angle", folder / "front.png"),
        ]:
            img = np.array(Image.open(path))
            g = img[:, :, :3].mean(2)
            boxes = list(edges(g, img[:, :, 3] > 0))
            for i, c in enumerate([61, 93, 125]):
                # Exact lighting is supplied to both cases to remove a confound.
                params, cost, _ = solve(
                    g,
                    [c - 10, c + 10, 75, 103],
                    np.array([[-0.57 * 115, 0.58 * 115, 92, 72], [0, 0, 23, 72]])
                    * 1.01,
                )
                rows.append(
                    dict(
                        tag=t,
                        source=source,
                        index=i,
                        cost=cost.min(),
                        best=params[cost.argmin(), 1],
                        boxes=len(boxes),
                    )
                )
            print(t, source, np.round([r["cost"] for r in rows[-3:]], 2), boxes)
    save(dst / "normals.csv", rows)
