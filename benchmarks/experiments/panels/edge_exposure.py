"""Break near-ties in image error using the visibility of supported parent caps."""

import numpy as np
from lamp import at
from part_fit import draw, project, shape


def exposure(mesh, views, light, parts, extras):
    parents = {
        int(np.argmin([np.linalg.norm((p[:2] - q[:2]) / p[2:4]) for p in parts]))
        for q in extras
    }
    hits = 0
    total = 0
    for view in views:
        n = len(view.mask)
        y, x = np.indices((n, n))
        z = mesh.render(view.name, n)[0]
        for i in sorted(parents):
            p = parts[i]
            t, d, gray = draw(
                x, y, *project(*shape(p[:7], p[7], n), view.R, n), at(light, view.name)
            )
            agrees = (t > 0.04) & view.mask & (abs(gray - view.rgb.mean(2)) < 5)
            if agrees.sum() < 20:
                continue
            total += int(agrees.sum())
            hits += int((abs(z[agrees] - d[agrees]) < 0.15).sum())
    return hits / max(1, total)


def select(options, views, light, parts, extras):
    best = min(options, key=lambda q: q[2])
    if not len(extras) or best[0] == "raw":
        return best, {}
    near = [
        opt for opt in options if opt[2] <= 1.01 * best[2] and opt[2] < options[0][2]
    ]
    coverage = {key: exposure(m, views, light, parts, extras) for key, m, _ in near}
    return max(near, key=lambda q: (coverage[q[0]], -q[2])), coverage
