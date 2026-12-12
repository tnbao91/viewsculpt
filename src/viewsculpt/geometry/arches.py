"""Model a convex underside visible between four rounded supports."""

import numpy as np
from scipy import ndimage as nd

from ..mesh import Mesh
from ..mesh.surface import guard


class MissingCentralProfile(ValueError):
    """Separated supports with no measurable underside profile."""


def runs(m):
    return np.flatnonzero(np.diff(np.r_[False, m, False])).reshape(-1, 2)


def detect(vs):
    d = {v.name: v.mask for v in vs}
    if not {"front", "back", "left", "right"} <= d.keys() or not d["front"].any():
        raise ValueError("Incomplete side profiles")
    n = len(d["front"])
    bottom = np.where(d["front"])[0].max()
    zones = []
    for j in range(bottom, max(0, bottom - n // 2), -1):
        a, b = [runs(d[k][j]) for k in ["front", "left"]]
        if len(a) == len(b) == 2 and np.diff([a, b], axis=2).min() >= 6:
            zones.append(j)
        elif zones:
            break
    if len(zones) < 6 or bottom - zones[0] > 4:
        raise ValueError("No separated foot contact")
    top = zones[-1]
    sizes = np.array([[runs(d[k][y]) for k in ("front", "left")] for y in zones])
    r = np.median(np.diff(sizes, axis=-1)) / 2
    if r < 4:
        raise ValueError("Supports are too thin")
    if top < 1.5 * r or top < 3 or bottom - top > 5 * r:
        raise ValueError("Unconstrained support length")
    if any(
        np.mean(d[a] != d[b][:, ::-1]) > 0.006
        for a, b in [("front", "back"), ("left", "right")]
    ):
        raise ValueError("Opposing outlines disagree")
    return int(bottom), int(top), float(r)


def slices(obj, vs, bottom, top, r):
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    masks = {v.name: v.mask for v in vs}
    z = {k: obj.render(k, n)[0] for k in ("front", "left", "back", "right")}
    coord = np.arange(n)
    result = {}
    split = np.array([runs(masks[k][top]).mean() for k in ("front", "left")])
    for j in range(top - int(r * 1.5), bottom + 1):
        # x outer boundary rendered from either side, z outer from front and back
        fields = [
            (mid - z["left"][j], mid + z["right"][j, ::-1]),
            (mid - z["back"][j, ::-1], mid + z["front"][j]),
        ]
        bounds = []
        for i in range(2):
            for k in range(2):
                xs = fields[0][i]
                zs = fields[1][k]
                usex = (coord >= split[1]) == bool(k)
                usez = (coord >= split[0]) == bool(i)
                lo = np.where(usex & np.isfinite(xs))[0]
                hi = np.where(usez & np.isfinite(zs))[0]
                if not len(lo) or not len(hi):
                    continue
                x0 = (np.max if i else np.min)(xs[lo])
                z0 = (np.max if k else np.min)(zs[hi])
                # robust fit an ellipse to both visible arcs
                a = (1 - 2 * i) * (xs - x0)
                b = (1 - 2 * k) * (zs - z0)
                p = np.vstack(
                    [
                        np.stack(
                            (
                                xs[usex & (a < 1.25 * r) & np.isfinite(a)],
                                coord[usex & (a < 1.25 * r) & np.isfinite(a)],
                            ),
                            1,
                        ),
                        np.stack(
                            (
                                coord[usez & (b < 1.25 * r) & np.isfinite(b)],
                                zs[usez & (b < 1.25 * r) & np.isfinite(b)],
                            ),
                            1,
                        ),
                    ]
                )
                p = (p - [x0, z0]) * [1 - 2 * i, 1 - 2 * k]
                p = p[(p.max(1) < 3 * r) & (p.min(1) > -2)]
                if len(p) < 9:
                    continue
                radii = np.median(p, axis=0).clip(0.6 * r, 1.3 * r)
                for _ in range(8):
                    unit = p / radii - 1
                    norm = np.maximum(np.linalg.norm(unit, axis=1), 0.001)
                    e = norm - 1
                    J = -unit * (unit + 1) / (radii * norm[:, None])
                    w = 1 / (1 + (e / 0.10) ** 2)
                    delta = np.linalg.lstsq(J * w[:, None], -e * w, rcond=None)[0]
                    radii = np.clip(radii + delta, 0.18 * r, 1.6 * r)
                center = [x0, z0] + radii * [1 - 2 * i, 1 - 2 * k]
                bounds.append([*center, *radii, np.median(abs(e)), len(p)])
        if len(bounds) != 4:
            continue
        result[j] = np.asarray(bounds)

    return result, split


def prepare(m, vs):
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    bottom, top, r = detect(vs)
    mask = {v.name: v.mask for v in vs}
    profiles = []
    for name in ("front", "left"):
        spans = []
        for j in range(top - int(1.2 * r), top + 1):
            row = runs(mask[name][j])
            if len(row) == 3:
                spans.append((j, (row[1].sum() - 1) / 2, np.diff(row[1]).item() / 2))
        profiles.append(np.array(spans))
    k = np.argmax(list(map(len, profiles)))
    if len(profiles[k]) < 2:
        raise MissingCentralProfile("No separate central profile")
    a = profiles[k]
    y0 = a[:, 0].min()
    y1 = a[:, 0].max()
    if np.any(np.diff(a[:, 0]) != 1) or top - y1 > 2 or np.ptp(a[:, 1]) > 0.4 * r:
        raise ValueError("Irregular central profile")
    # Near the low point of a convex body, squared radius decreases
    # approximately linearly with the row number.
    coeff, offset = np.polyfit(a[:, 0], a[:, 2] ** 2, 1)
    if coeff >= -1 or a[-1, 2] > 0.85 * a[0, 2]:
        raise ValueError("The center does not taper")
    data, split = slices(m, vs, bottom, top, r)
    usable = [row for j, row in data.items() if top <= j <= bottom - 3]
    if len(usable) < 4 or np.percentile(np.stack(usable)[:, :, 4], 90) > 0.10:
        raise ValueError("Inconsistent support arcs")
    end = np.clip(-offset / coeff, y1, y1 + 1)
    h = end - y0
    center = split.copy()
    center[k] = np.median(a[:, 1])
    radius = np.zeros(2)
    radius[k] = np.sqrt(-coeff * h)
    if len(profiles[1 - k]) and profiles[1 - k][0, 2] >= 3:
        b = profiles[1 - k]
        center[1 - k] = np.median(b[:, 1])
        radius[1 - k] = np.median(b[:, 2] * np.sqrt(h / np.maximum(0.2, end - b[:, 0])))
    else:
        p, q = [
            m.render(name, n)[0]
            for name in (("front", "back") if k == 0 else ("left", "right"))
        ]
        i = int(center[k])
        j = int(y0)
        radius[1 - k] = 0.5 * (p[j, i] + q[j, n - 1 - i]) * 0.82
    if (
        not np.isfinite(radius).all()
        or radius.min() < 0.35 * r
        or radius.max() > 3 * r
        or h > r
    ):
        raise ValueError("Unreliable central radius")
    rows = np.array(list(data))
    table = nd.gaussian_filter1d(np.stack(list(data.values()))[:, :, :4], 1, axis=0)

    def residual(v, margin):
        y = mid - v[:, 1]
        xz = v[:, [0, 2]] + mid
        cap = y - y0 + margin
        belly = (np.sum(((xz - center) / radius) ** 2, axis=1) - 1) * h + y - y0
        dist = np.minimum(cap, belly)
        for part in table.transpose(1, 2, 0):
            params = np.column_stack([np.interp(y, rows, series) for series in part])
            u = (xz - params[:, :2]) / params[:, 2:]
            err = (np.linalg.norm(u, axis=1) - 1) * params[:, 2:].mean(1)
            dist = np.minimum(dist, err)
        return np.clip(dist, 0, 6) * np.clip((bottom - y) / 4, 0, 1)

    def trim(vertices):
        """Reduce excess on inward-facing arcs, keeping toes and outer contours."""
        v = vertices * n / 2
        xz = v[:, [0, 2]] + mid
        y = mid - v[:, 1]
        change = np.zeros_like(xz)
        fade = np.clip((y - top + 8) / 6, 0, 1) * np.clip((bottom - y) / 6, 0, 1)
        for i, part in enumerate(table.transpose(1, 2, 0)):
            p = np.column_stack([np.interp(y, rows, series) for series in part])
            u = (xz - p[:, :2]) / p[:, 2:]
            norm = np.maximum(np.linalg.norm(u, axis=1), 0.01)
            inward = u * [1 - 2 * (i // 2), 1 - 2 * (i % 2)]
            weight = (
                np.clip(inward.min(1) * 2 + 0.15, 0, 1)
                * fade
                * np.clip((1.6 - norm) * 3, 0, 1)
            )
            excess = np.clip((norm - 1) * p[:, 2:].mean(1), 0, 2.5)
            change -= u / norm[:, None] * (weight * excess)[:, None]
        v[:, [0, 2]] += change
        return v * 2 / n

    margin = min(9, max(2, round(1.5 * h)))
    return (
        residual,
        trim,
        int(y0),
        margin,
        dict(
            first_row=int(y0),
            last_row=int(y1),
            foot_row=bottom,
            center=center.tolist(),
            radii=radius.tolist(),
            margin=margin,
        ),
    )


def warp(m, vs, residual, start, margin):
    """Lift entire columns with a smooth falloff to preserve overlying geometry."""
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    v = m.vertices * n / 2
    z, _ = m.render("bottom", n)
    # bottom view points positive z upward
    y = mid + z[::-1]
    ij = np.where(np.isfinite(y) & (y >= start - margin))
    xyz = np.stack([ij[1] - mid, mid - y[ij], ij[0] - mid], 1)
    initial = xyz[:, 1].copy()
    for _ in range(12):
        xyz[:, 1] += np.minimum(residual(xyz, margin), 1)
    lift = np.zeros_like(y)
    lift[ij] = np.minimum(xyz[:, 1] - initial, margin + 3)
    lift = nd.gaussian_filter(lift, 1.4)
    x, y, z = v.T
    shift = nd.map_coordinates(lift, [mid + z, mid + x], order=1)
    fall = np.clip((mid - y - start + margin + 14) / 14, 0, 1)
    moved = v.copy()
    moved[:, 1] += shift * fall
    obj, stats = guard(m.vertices, moved * 2 / n, m.faces)
    return Mesh(obj, m.faces), stats["changed"]


def refine(mesh, views, *, mirror=False):
    """Refit the visible surfaces while retaining the inferred underside."""
    import trimesh

    from ..fusion.clay import measure, relight
    from ..refinement.envelope import compare

    try:
        residual, trim, start, margin, info = prepare(mesh, views)
    except MissingCentralProfile as exc:
        return mesh, dict(
            selected=False, reason=str(exc), stage="profile", check_sections=True
        )
    except ValueError as exc:
        return mesh, dict(selected=False, reason=str(exc), stage="profile")
    raw, changed = warp(mesh, views, residual, start, margin)
    before = measure(mesh, views)
    prior = measure(raw, views)
    fitted, fit = (
        relight(raw, views, prior, mirror=True)
        if mirror
        else relight(raw, views, prior)
    )
    # Let photo fitting dominate away from the reconstructed contact zones.
    lift = (raw.vertices[:, 1] - mesh.vertices[:, 1]) * len(views[0].mask) / 2
    # The bilateral pass has a separate fine fit, so pin the lifted area more tightly.
    attenuation = 0.87 if mirror else 0.67
    blend = (0.92 - attenuation * np.clip(lift / 2, 0, 1))[:, None]
    positions = raw.vertices + blend * (fitted.vertices - raw.vertices)
    v, checks = guard(raw.vertices, positions, mesh.faces)
    v, trim_checks = guard(v, trim(v), mesh.faces)
    candidate = Mesh(v, mesh.faces)
    if mirror:
        from ..refinement.normal_fit import propose, settle_outline

        candidate, info["normal_fit"] = propose(
            candidate, views, mirror=True, weight=30
        )
        candidate, info["outline"] = settle_outline(candidate, views)
        v = candidate.vertices
    info["mirror"] = mirror
    after = measure(candidate, views)
    drift, holes = compare(mesh, candidate, views)
    original = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    final = trimesh.Trimesh(v, mesh.faces, process=False)
    if not original.is_volume:
        raise ValueError("Invalid starting volume")
    ratio = float(final.volume / original.volume)
    if not np.isfinite([before, prior, after, ratio]).all():
        raise ValueError("Nonfinite underside score")
    ok = bool(
        after < before * 0.99
        and max(drift) < 0.002
        and max(holes, default=0) <= 0.02
        and 0.96 <= ratio <= 1.01
        and final.is_volume
        and final.body_count == 1
    )
    info.update(
        selected=ok,
        before=before,
        raw=prior,
        after=after,
        volume_ratio=ratio,
        mask_drift=drift,
        hole_drift=holes,
        refit=fit["accepted"],
        limited=changed,
        surface=checks,
        trim=trim_checks,
    )
    return (candidate if ok else mesh), info
