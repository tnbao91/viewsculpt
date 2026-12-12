"""Estimate a radial envelope and repeated relief from registered views."""

import numpy as np
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from ..mesh import Mesh


def profile(views):
    sides = [v for v in views if v.name in ("front", "back", "left", "right")]
    roofs = [v.mask for v in views if v.name == "top"]
    if len(sides) != 4 or len(roofs) != 1:
        return
    top = roofs[0]
    n = len(top)
    masks = np.stack([v.mask for v in sides])
    if not np.array_equal(masks, np.broadcast_to(masks[0], masks.shape)):
        return
    mask = masks[0]
    width = mask.sum(1)
    rows = np.flatnonzero(width)
    if (
        len(rows) < n * 0.45
        or width.max() < 24
        or np.ptp(rows) + 1 != len(rows)
        or width.max() > 0.75 * len(rows)
    ):
        return
    left = mask[rows].argmax(1)
    if (
        np.any(left * 2 + width[rows] != n)
        or np.any(~mask[rows, n // 2])
        or np.any(np.diff(mask[rows].astype(int), axis=1).clip(0).sum(1) != 1)
    ):
        return
    coord = np.arange(n) - (n - 1) / 2
    rho = np.hypot(coord[:, None], coord)
    disk = rho <= width.max() / 2
    if (disk ^ top).sum() > 0.028 * disk.sum() or not np.array_equal(
        nd.binary_fill_holes(top), top
    ):
        return
    return sides, width / 2, rho, top.T


def relief(sides, r, info):
    # A paired shadow and highlight on opposite flanks distinguishes a
    # repeated shoulder from a monotonic change in printed base color.
    n = len(r)
    cut = np.r_[0, np.where(np.diff(r) != 0)[0] + 1, n]
    for a, b in zip(cut[:-1], cut[1:]):
        radius = r[a]
        if b - a < max(7, 0.05 * n) or radius < 12 or a < 5 or b > n - 5:
            continue
        lip = min(np.median(r[a - 5 : a]), np.median(r[b : b + 5]))
        if not 1.5 <= lip - radius <= 0.2 * radius:
            continue
        grey = np.stack(
            [np.median(v.rgb[a + 1 : b - 1].mean(2), axis=0) for v in sides]
        )
        signals = []
        for sign in [-1, 1]:
            p = grey[:, ::sign][:, n // 2 :]
            base = p[:, 4:-4]
            before, after = p[:, :-8], p[:, 8:]
            dip = (np.minimum(before, after) - base) / (base + 6)
            peak = (base - np.maximum(before, after)) / (base + 6)
            # At an albedo change, compare each flank only to the same
            # material outside it. Require a separate chromaticity jump.
            rgb = np.stack([np.median(v.rgb[a + 1 : b - 1], axis=0) for v in sides])[
                :, ::sign
            ][:, n // 2 :].astype(float)
            chrom = rgb / np.maximum(rgb.sum(2, keepdims=True), 1)
            jump = np.linalg.norm(chrom[:, 4:-4] - chrom[:, 3:-5], axis=2) > 0.07
            dip = np.where(jump, (after - base) / (base + 6), dip)
            peak = np.where(jump, (base - after) / (base + 6), peak)
            signals.append([np.median(z, axis=0) for z in (dip, peak)])
        candidates = []
        for i in range(int(radius * 0.23), int(radius * 0.64)):
            for j in range(max(i - 2, 4), i + 3):
                if i < 4:
                    continue
                strength = max(
                    min(signals[0][k][i - 4], signals[1][1 - k][j - 4])
                    for k in range(2)
                )
                candidates.append((strength, (i + j + 1) / 2))
        if candidates and max(candidates)[0] > 0.12:
            strength, edge = max(candidates)
            info.append(
                dict(
                    start=int(a), end=int(b), edge=float(edge), strength=float(strength)
                )
            )
            yield a, b, lip, edge


def subpixel(r):
    """Smooth within each pixel interval. Keep hard ledges separate."""
    out = r.copy()
    split = np.r_[0, np.where(abs(np.diff(r)) >= 2)[0] + 1, len(r)]
    for a, b in zip(split[:-1], split[1:]):
        if b - a < 6 or not np.ptp(r[a:b]):
            continue
        y = r[a:b]
        # Solve for a low curvature profile consistent with quantized radii.
        x = y.copy()
        for _ in range(140):
            d = np.diff(x, 2)
            x -= 0.06 * (np.diff(np.pad(d, 2), 2) + 0.028 * (x - y))
            x = np.clip(x, y - 0.46, y + 0.46)
        out[a:b] = x
    return out


def build(data, info):
    sides, r, rho, top = data
    n = len(r)
    coord = abs(np.arange(n) - (n - 1) / 2)
    tangent = np.minimum(coord[:, None], coord)
    field = np.clip(
        subpixel(r)[::-1][None, :, None].astype("f") - rho[:, None, :].astype("f"),
        -3,
        3,
    )
    inner, outer = rho[top].max(), rho[~top].min()
    limit = (inner + outer) / 2 + 0.012 if inner < outer else np.sqrt(top.sum() / np.pi)
    field = np.minimum(field, (limit - rho).astype("f")[:, None, :].clip(-3, 3))
    for a, b, lip, edge in relief(sides, r, info):
        ridge = np.minimum(lip - 0.25 - rho, tangent - edge * rho / ((r[a] + lip) / 2))
        field[:, n - b : n - a, :] = np.maximum(
            field[:, n - b : n - a, :], ridge[:, None, :]
        )
    field = nd.gaussian_filter(field, 0.72)

    field = np.copysign(np.maximum(abs(field), 0.003), field)
    v, f, *_ = marching_cubes(field, 0, allow_degenerate=False)
    return Mesh((v - (n - 1) / 2) * 2 / n, f[:, ::-1].copy())


def consider(views, size, result):
    from ..fusion.correspondence import agreement
    from ..fusion.multiview import topology
    from ..mesh.surface import guard
    from .contour import errors, project

    report = result[3]["multiview"]
    if len(views) != 5 or report.get("handles") or report.get("parts", 1) != 1:
        return result
    data = profile(views)
    if data is None:
        return result
    from . import vessel

    info = report["radial"] = dict(accepted=False, bands=[])
    params = vessel.frustum(data[1])
    if params is not None:
        fit = info["vessel"] = dict(accepted=False)
        try:
            return vessel.consider(views, size, result, params, fit)
        except (ValueError, np.linalg.LinAlgError) as exc:
            fit["reason"] = str(exc)[:160]
            report["cavity_depth"] = dict(
                status="unresolved",
                reason=fit["reason"],
                warning="The fallback surface may fill a cavity. Its floor depth is not verified.",
            )
    try:
        top = next(v for v in views if v.name == "top")
        rho = data[2]
        radius = data[1].max()
        center = np.median(top.depth[rho < radius * 0.16])
        for k in np.arange(0.2, 0.9, 0.1):
            ring = top.depth[(rho >= radius * k) & (rho < radius * (k + 0.1))]
            if np.median(ring) > center + size * 0.012:
                raise ValueError("Possible open rim")
        trial = project(build(data, info["bands"]), views, steps=6, passes=6)
        if topology(trial.vertices, trial.faces) != (1, 0):
            raise ValueError("Invalid radial topology")
        counts = [int(a.sum()) for a in errors(trial, views)]
        info["after"] = counts
        if sum(counts) > sum(report["mask_errors"]):
            raise ValueError("Silhouette mismatch")
        old = agreement(Mesh(result[0] * 2 / size, result[1]), views)
        new = agreement(trial, views)
        info.update(original=old, proposal=new)
        if not (
            new["normal"] < min(0.30, 1.1 * old["normal"])
            and new["depth"] < 1.3 * old["depth"]
            and new["shading"] < old["shading"]
        ):
            raise ValueError("Weak image support")
        pos, surface = guard(trial.vertices, trial.vertices, trial.faces)
        info["accepted"] = True
        report.update(
            previous=report["selected"],
            selected="radial",
            mask_errors=counts,
            parts=1,
            handles=0,
        )
        return (
            pos * (size / 2),
            trial.faces,
            [],
            dict(multiview=report, surface=surface),
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        info["reason"] = str(exc)[:160]
        return result
