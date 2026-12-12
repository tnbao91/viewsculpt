"""Adjust controls within a validated inset, preserving projected silhouettes."""

import numpy as np

from ..fusion.clay import measure
from ..fusion.sweep import illumination
from ..mesh import Mesh
from ..mesh.surface import guard
from .cap_profile import solve
from .contour import errors
from .grip import preserve
from .keybed import polish


def fit(m, v, p, lit):
    g = v.rgb.mean(2)
    z = m.render(v.name, 192)[0]
    floor = p["lip"] - p["final_depth"]
    out = []
    profiles = []
    for part in p["parts"]:
        a, b, c, d = part
        h = np.percentile(z[c:d, a:b], 95) - floor
        pars, cost, obs = solve(g, part, lit)
        if not cost.min() <= 2.5 or not h > 1:
            raise ValueError("Unreliable bevel fit")
        low = np.min(pars[cost < cost.min() + 0.3, 1])
        ceiling = p["final_depth"] - 0.4
        high = np.max(pars[cost < cost.min() + 0.3, 1])
        # Straight walls can be completely occluded. Favor the short end.
        target = min(low + 0.4 * min(1, high - low), ceiling)
        profiles.append(
            dict(
                prior=float(h),
                viable_min=float(low),
                viable_max=float(high),
                cost=float(cost.min()),
                target=float(target),
                edges=[list(map(int, e)) for e in obs],
            )
        )
        out.append((part, h, np.clip(target - h, -0.65, 2.75)))
    return out, profiles


def refine(m, vs, p):
    if not p.get("selected"):
        raise ValueError("No accepted keybed")
    v = next(v for v in vs if v.name == p["view"])
    fits, profiles = fit(m, v, p, illumination(m, vs)[2])
    q = m.vertices @ v.R.T * 96
    x, y, z = q.T
    x = x + 95.5
    y = 95.5 - y
    floor = p["lip"] - p["final_depth"]
    change = np.zeros_like(x)
    for (a, b, c, d), h, delta in fits:
        edge = np.maximum.reduce([a - x, x - b + 1, c - y, y - d + 1])
        blend = np.clip((z - floor - 0.4) / (h - 0.8), 0, 1)
        cap = np.clip((4 - edge) / 3, 0, 1) * blend**2 * (3 - 2 * blend)
        change += delta * cap
    offset = np.clip(np.mean([abs(i[-1]) for i in fits]) * 0.8, 0, 0.65)
    if offset < 0.1:
        raise ValueError("Negligible displacement")
    if offset:
        a, b, c, d = p["box"]
        dist = np.minimum.reduce([x - a + 0.5, b - x + 0.5, y - c + 0.5, d - y + 0.5])
        ramp = np.clip(dist / 2 + 0.5, 0, 1)
        change -= (
            offset * ramp**2 * (3 - 2 * ramp) * np.clip((z - floor + 10) / 8, 0, 1)
        )
    b = q.copy()
    b[:, 2] += change
    raw = preserve(q, b, m.faces, change != 0)
    raw, _ = guard(m.vertices, raw @ v.R / 96, m.faces)
    obj = Mesh(raw, m.faces)
    obj = polish(m, obj, vs, 60)
    before = measure(m, vs)
    after = measure(obj, vs)
    info = dict(
        selected=False,
        view=v.name,
        profiles=profiles,
        depth_ambiguous=True,
        proposed_floor_shift=float(offset),
        photo_before=before,
        photo_after=after,
    )
    if not after < before:
        return m, dict(info, reason="No shading improvement")
    if any((y & ~x).any() for x, y in zip(errors(m, vs), errors(obj, vs))):
        return m, dict(info, reason="New mask errors")
    return obj, dict(info, selected=True)
