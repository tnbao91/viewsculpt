"""Post-holdout diagnosis. Apply a smooth displacement defined in image space."""

import numpy as np
from meridian_check import Mesh, case, meridian, score
from scipy import ndimage as nd

from viewsculpt import basin
from viewsculpt.clay_math import fragments
from viewsculpt.images import ROT

o, m, vs = case("flared")
top, cx, cy, outer, rim, lit, dark = meridian.calibrate(vs)
gray = top.rgb.mean(2)
cx, cy = meridian.center_of_opening(gray, cx, cy, outer)
r, z, loss = meridian.trace(gray, cx, cy, outer, lit, dark)
print("opening", cx, cy, -z[0], loss)
v = m.vertices * 96
x, h, t = v.T
d = m.render("top", 192)[0]
y, i = np.indices(gray.shape)
target = rim + np.interp(np.hypot(i - cx, y - cy), r, z)
residual = np.where(np.isfinite(d), d - target, 0)
pinned = np.zeros(len(x), bool)
for name in ("front", "left", "right", "back", "bottom"):
    ids, _, _ = fragments(v @ ROT[name].T, m.faces, 192)
    pinned[m.faces[ids[ids >= 0]]] = True
visible = nd.map_coordinates(
    np.where(np.isfinite(d), d, -192), [t + 95.5, x + 95.5], order=1
)
for width in (4, 8, 13):
    for smooth in (1, 3, 6):
        field = nd.gaussian_filter(residual, smooth)
        delta = nd.map_coordinates(field, [t + 95.5, x + 95.5], order=1)
        from scipy.spatial import cKDTree

        proximity = cKDTree(v[pinned]).query(v)[0]
        u = np.clip((proximity - 1) / width, 0, 1)
        delta *= u * u * (3 - 2 * u) * np.clip((rim - h - 1) / width, 0, 1)
        delta *= np.clip((h - visible + 4) / 3, 0, 1) * np.clip(
            (0.66 * outer - np.hypot(x + 95.5 - cx, t + 95.5 - cy)) / 12, 0, 1
        )
        a, b, c = v[m.faces.T]
        N = np.cross(b - a, c - a)
        for attempt in range(8):
            moved = v.copy()
            moved[:, 1] -= delta
            a, b, c = moved[m.faces.T]
            bad = (N * np.cross(b - a, c - a)).sum(1) < 0.35 * (N * N).sum(1)
            if not bad.any():
                break
            distances = cKDTree(v[np.unique(m.faces[bad])]).query(v)[0]
            u = np.clip((distances - 1) / 10, 0, 1)
            delta *= u * u * (3 - 2 * u)
        raw = delta.copy()
        delta = meridian.project(v, m.faces, delta)
        repair = abs(raw - delta).max()
        b = v.copy()
        b[:, 1] -= delta
        try:
            obj, _ = basin.validate(m, vs, Mesh(b / 96, m.faces), {})
        except ValueError as exc:
            print(width, smooth, exc)
            continue
        a = score(o.render("top", 192), obj.render("top", 192))
        print(
            width,
            smooth,
            round(repair, 3),
            round(a["depth_mae"], 3),
            round(a["normal_deg"], 3),
        )
