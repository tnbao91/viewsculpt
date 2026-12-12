"""Compare real rendered shading around each fitted path using the same fitted light."""

import numpy as np
from curve_build import paths
from lamp import at, lights
from scipy.spatial import cKDTree

from viewsculpt import Mesh


def validate_images(src, m, rows, views):
    n = len(views[0].mask)
    mid = (n - 1) / 2
    curves = paths(rows, n)
    y, x = np.indices((n, n))
    xy = np.stack([x, y], axis=-1)
    result = np.zeros((len(curves), len(views)))
    light = lights(src, views)
    for j, v in enumerate(views):

        def image(obj):
            z, p = obj.render(v.name, n)
            return z, np.maximum(*[p @ g[:3] + g[3] for g in at(light, v.name)])

        z, initial = image(src)
        d, final = image(m)
        observed = v.rgb.mean(2)
        gain = abs(initial - observed) - abs(final - observed)
        for i, (p, r) in enumerate(curves):
            q = p @ v.R.T
            projected = q[:, :2] * np.array([1, -1]) + mid
            dist, idx = cKDTree(projected).query(xy)
            check = (
                (dist < 1.25)
                & (d < q[idx, 2] + 2)
                & v.mask
                & np.isfinite(z)
                & np.isfinite(d)
            )
            if check.any():
                result[i, j] = gain[check].sum()
    return result


if __name__ == "__main__":
    import json

    from curve_trial import dest, src, views

    rows = json.loads((dest / "search.json").read_text())
    for name in ["cotan-1.3", "cli/reduced"]:
        m = Mesh.load(dest / (name + ".glb"))
        print(name, validate_images(src, m, rows, views).round(1))
