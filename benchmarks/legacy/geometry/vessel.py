"""Compare solid and hollow frusta under a common diffuse light."""

import numpy as np
import trimesh

from ..mesh import Mesh


def frustum(r):
    rows = np.flatnonzero(r)
    y = (len(r) - 1) / 2 - rows
    slope, offset = np.polyfit(y, r[rows], 1)
    low, high = y.min() - 0.5, y.max() + 0.5
    b, a = offset + slope * low, offset + slope * high
    if b < 12 or slope < -0.003 or np.max(abs(slope * y + offset - r[rows])) > 0.64:
        return
    return float(low), float(high), float(b), float(a)


def lathe(params, w, d, n, shift=0, *, outer=(), inner=()):
    low, high, b, a = params
    path = [(0, low), (b, low), (a, high)]
    if d:
        path.extend(
            [(a - w, high), (a - w - (a - b) * d / (high - low) + shift, high - d)]
        )
    path.append((0, high - d))
    for i, rings in [(3, inner if d else ()), (1, outer)]:
        if rings:
            p, q = np.array(path[i : i + 2])
            path[i + 1 : i + 1] = [p + t * (q - p) for t in rings]
    obj = trimesh.creation.revolve(np.array(path), sections=96)
    x, y, z = obj.vertices.T
    return Mesh(np.c_[x, z, -y] * (2 / n), obj.faces)


def fit(views, params, info, *, outer=(), inner=()):
    n = len(views[0].mask)
    low, high, b, a = params
    h = high - low
    top = next(v for v in views if v.name == "top")
    if top.rgb[top.mask].mean(1).std() < 8:
        raise ValueError("Top shading cannot distinguish solid and hollow")
    q = np.arange(n) - (n - 1) / 2
    center = top.rgb[np.hypot(q[:, None], q) < a * 0.25].mean(1)
    flat = center.std() < 1
    if flat and a - b < 2:
        raise ValueError("Insufficient taper for faceted depth recovery")
    info["faceted"] = bool(flat)
    # Use disjoint spatial blocks for fitting and model selection.
    samples = []
    for v in [top, next(v for v in views if v.name == "front")]:
        y, x = np.where(v.mask)
        ids = np.arange(0, len(y), max(1, len(y) // 1400))
        y, x = y[ids], x[ids]
        samples.append(
            (v.name, y, x, v.rgb[y, x].mean(1), ((x // 11 + 2 * (y // 11)) % 4) == 0)
        )
    target = np.concatenate([s[3] for s in samples])
    hold = np.concatenate([s[4] for s in samples])
    floor = np.percentile(target[~hold], 2)
    rings = dict(outer=outer, inner=inner) if outer or inner else {}
    cache = {}
    lights = {}

    def observed(m, k, y, x):
        if not flat:
            return m.render(k, n)[1][y, x]
        from ..fusion.clay_math import fragments
        from ..mesh import rotation

        v = m.vertices @ rotation(k).T * (n / 2)
        ids = fragments(v, m.faces, n)[0][y, x]
        normals = trimesh.Trimesh(v, m.faces, process=False).face_normals
        return np.where((ids >= 0)[:, None], normals[ids], 0)

    def cost(w, d, shift=0):
        if (w, d, shift) in cache:
            return cache[w, d, shift]
        m = lathe(params, w, d, n, shift, **rings)
        normals = np.concatenate([observed(m, k, y, x) for k, y, x, *_ in samples])
        x = np.c_[normals, np.ones(len(target))]
        keep = ~hold
        for _ in range(4):
            g = np.linalg.lstsq(x[keep], target[keep], rcond=None)[0]
            pred = x @ g
            keep = (pred > floor) & ~hold
        lights[w, d, shift] = g.tolist()
        delta = abs(np.maximum(pred, floor) - target)
        cache[w, d, shift] = (
            float(delta[~hold].mean()),
            float(delta[hold].mean()),
            float(g[2]),
        )
        return cache[w, d, shift]

    cost(0, 0)
    # Keep the coarse grid bounded for large input sizes.
    for w in np.unique(
        np.rint(
            np.linspace(
                2,
                int(min(b * 0.48, a * 0.32)),
                min(14, int(min(b * 0.48, a * 0.32)) - 1),
            )
        ).astype(int)
    ).tolist():
        for d in np.linspace(6, h - 2, 10):
            cost(w, float(round(d)))

    def best():
        return min(cache, key=lambda p: cache[p][0])

    w, d, shift = best()
    if d:
        for depth in range(
            max(3, int(d - h * 0.08)),
            min(int(h - 1), int(d + h * 0.08) + 1),
            max(2, int(h / 80)),
        ):
            for width in (w - 0.5, w, w + 0.5):
                cost(width, depth)
    w, d, shift = best()
    # Search a second family with free inner slope while keeping the
    # observed radius at the bottom of the cavity nearly constant.
    if d and not flat and cache[w, d, shift][0] < 4:
        slope = (a - b) / h
        for depth in range(4, int(h - 1), max(2, round(h / 36))):
            for delta in (-0.35, 0, 0.35):
                offset = (depth - d) * slope + delta
                if -b * 0.25 <= offset <= w - 0.75 and offset <= depth * slope:
                    cost(w, depth, offset)
        w, d, shift = best()
        for depth in range(max(3, int(d) - 4), min(int(h - 1), int(d) + 5)):
            for offset in {0, shift, shift + (depth - d) * slope}:
                if offset <= w - 0.75 and offset <= depth * slope:
                    cost(w, depth, offset)
        w, d, shift = best()
    if flat and d:
        for depth in range(max(3, int(d) - 4), min(int(h - 1), int(d) + 5)):
            cost(w, depth)
        w, d, shift = best()
    fit_error, check, z = cache[w, d, shift]
    rivals = [pair for pair in cache if abs(pair[1] - d) > h * 0.2]
    other = min(rivals, key=lambda p: cache[p][0])
    info.update(
        light=lights[w, d, shift],
        ambient=float(floor),
        shift=shift,
        width=w,
        depth=d,
        fit=fit_error,
        holdout=check,
        alternative=other[1],
        alt_error=cache[other][1],
        solid=cache[0, 0, 0][1],
        light_z=z,
    )
    return lathe(params, w, d, n, shift, **rings)


def consider(views, size, result, params, info):
    from ..fusion.clay import measure
    from ..fusion.multiview import topology
    from ..mesh.surface import guard
    from .contour import errors
    from .vessel_rings import choose

    trial = choose(views, params, info, fit, lathe)
    if not info["faceted"] and info.get("inner"):
        from ..refinement.vessel_refine import refine

        try:
            candidate = refine(views, params, info, lathe)
            if candidate is not None:
                trial, update = candidate
                info.update(update)
        except (ValueError, np.linalg.LinAlgError) as exc:
            info["refinement_rejected"] = str(exc)[:160]
    if not (
        info["light_z"] > 0
        and info["fit"] < 3
        and info["holdout"] < min(3, 0.85 * info["alt_error"])
    ):
        raise ValueError("Ambiguous shading or depth")
    if topology(trial.vertices, trial.faces) != (1, 0):
        raise ValueError("Invalid vessel topology")
    counts = [int(a.sum()) for a in errors(trial, views)]
    info["after"] = counts
    if any(c > max(6, 0.006 * v.mask.sum()) for c, v in zip(counts, views)):
        raise ValueError("Inconsistent tapered silhouette")
    old = Mesh(result[0] * 2 / size, result[1])
    previous = measure(old, views)
    proposal = measure(trial, views)
    info.update(previous=previous, proposal=proposal)
    if info["faceted"]:
        # The exported shared vertices have averaged normals. Validate the
        # actual face normals against the three unused side views instead.
        from ..fusion.clay_math import fragments
        from ..mesh import rotation

        for v in views:
            if v.name in {"front", "top"}:
                continue
            p = trial.vertices @ rotation(v.name).T * (size / 2)
            ids = fragments(p, trial.faces, size)[0]
            normal = trimesh.Trimesh(p, trial.faces, process=False).face_normals
            inside = v.mask & (ids >= 0)
            g = np.array(info["light"])
            pred = np.maximum(info["ambient"], normal[ids[inside]] @ g[:3] + g[3])
            if np.mean(abs(pred - v.rgb[inside].mean(1))) > 3:
                raise ValueError("Faceted lighting mismatch")
    elif proposal >= 0.65 * previous:
        raise ValueError("Insufficient multiview gain")
    pos, surface = guard(trial.vertices, trial.vertices, trial.faces)
    report = result[3]["multiview"]
    info["accepted"] = True
    report["radial"]["accepted"] = True
    report["cavity_depth"] = dict(
        status="estimated",
        depth_px=info["depth"],
        alternative_px=info["alternative"],
        method="faceted" if info["faceted"] else "smooth",
        assumption="Shared diffuse light and matching interpolation of surface normals.",
    )
    report.update(
        previous=report["selected"],
        selected="vessel",
        mask_errors=counts,
        parts=1,
        handles=0,
    )
    return pos * (size / 2), trial.faces, [], dict(multiview=report, surface=surface)
