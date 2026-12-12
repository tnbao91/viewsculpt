"""Recover broad curved panels independently of their narrow supports."""

import numpy as np
from scipy import ndimage as nd

from .crossbar import detect
from .rim_depth import CYCLE, frames
from .sections import spans as intervals


def compatible(original, trial):
    from skimage.measure import marching_cubes

    from ..fusion.multiview import topology

    for axis in range(3):
        mask = original.max(axis) > 0
        if np.count_nonzero(mask ^ (trial.max(axis) > 0)) > 0.035 * mask.sum():
            return False

    def invariants(volume):
        v, f, *_ = marching_cubes(
            volume, 0, allow_degenerate=False, gradient_direction="ascent"
        )
        return topology(v, f)

    try:
        return invariants(original) == invariants(trial)
    except (ValueError, RuntimeError):
        return False


def refine(field, views, report):
    trial = field.copy()
    changes = {}
    _propose(trial, views, report["axis"], report["first"], report["end"], changes)
    if changes.get("rounded") and compatible(field, trial):
        field[:] = trial
        report.update(changes)


def _propose(field, views, axis, first, end, report):
    for name, g, start, cut, width in frames(views, max_ratio=0.95):
        if name != axis:
            continue
        n = len(field)
        layers = np.rot90(field, -CYCLE.index(name), axes=(0, 2))[:, ::-1, :]
        rows = np.arange(n)
        length = cut - start
        sigma = width * 0.021
        spans = g[0].mask[start:cut].sum(1)
        if np.unique(spans).size < 5 or np.unique(g[0].mask[first:end].sum(1)).size < 6:
            return
        target = layers[:, :cut, :].copy()
        side = g[1].mask[start:cut]
        z = np.where(side)[1]
        # Propagate the crosswise curvature of the overhead rim down
        # the panel, keeping the tilt measured by the side silhouette.
        axial = np.ptp(z) < 0.35 * width and len(intervals(g[1].mask[cut + 2])) == 1
        if axial:
            low = g[4].mask.argmax(0)
            cols = np.where(g[0].mask[start:cut].any(0))[0]
            cols = cols[4:-4]
            lower = nd.gaussian_filter1d(np.interp(rows, cols, low[cols]), sigma)
            try:
                _, _, upper = detect(g[0], g[1], g[4])
            except ValueError:
                upper = lower.copy()
            shift = np.maximum(0, upper.max() - upper)
            back = lower - lower.min()
            if shift.max() > 0.36 * np.ptp(z) or back.max() > 0.36 * np.ptp(z):
                return
        else:
            footprint = (target[:, start:cut] > 0).any(1)
            near = nd.gaussian_filter1d(footprint.argmax(1).astype(float), sigma)
            far = nd.gaussian_filter1d(
                n - 1 - footprint[:, ::-1].argmax(1).astype(float), sigma
            )
            active = np.flatnonzero(footprint.any(1))
            cols = active[int(2 * sigma) : -int(2 * sigma)]
            if not len(cols):
                return
            near = np.interp(rows, cols, near[cols])
            far = np.interp(rows, cols, far[cols])
        for y in range(start, cut):
            occ = np.where(side[y - start])[0]
            if not len(occ):
                continue
            if axial:
                cap = occ.max() + 0.5 - shift
                base = occ.min() - 0.5 + back
            else:
                base = near + min(0.07 * width, occ.min() - z.min()) - 0.5
                cap = far - min(0.07 * width, z.max() - occ.max()) + 0.5
            vals = np.minimum(cap[:, None] - rows, rows - base[:, None])
            w = np.clip((cut - y) / (0.23 * length), 0, 1)
            target[:, y] = np.minimum(target[:, y], w * vals.clip(-3, 3) + 3 * (1 - w))
        filtered = nd.gaussian_filter(target, sigma)
        weight = np.clip((cut - rows[:cut] - sigma) / (sigma * 2), 0, 1)
        layers[:, :cut] += weight[None, :, None] * (filtered - layers[:, :cut])
        # Add the two height profiles only after interpolating through
        # columns occluded by supports. Bound the correction at the rim.
        lo = first - int(2 * sigma)
        if lo <= cut or end >= n:
            return
        hi = end + 1
        band = layers[:, lo:hi, :].copy()
        cover = band > 0
        top = np.where(cover.any(1), cover.argmax(1), n)
        top[top < first - lo - 1] = n
        a, b = top.min(1), top.min(0)
        for profile in (a, b):
            valid = np.flatnonzero(profile < first - lo + sigma * 2)
            if len(valid) < 0.3 * width:
                return
            profile[:] = np.rint(
                nd.gaussian_filter1d(np.interp(rows, valid, profile[valid]), sigma)
            )
        cap = a[:, None] + b[None, :] - top.min()
        cap = np.minimum(cap, top + sigma * 1.5)
        for y in range(hi - lo):
            np.minimum(
                band[:, y],
                np.where(top < n, (y + 0.5 - cap).clip(-3, 3), 3),
                out=band[:, y],
            )
        filtered = nd.gaussian_filter(band, sigma, mode="constant", cval=-3)
        weight = np.clip((hi - lo - rows[: hi - lo] - sigma) / (sigma * 2), 0, 1)
        # Limit the relief to coherent interior edges. Dense print or
        # changing pigment is weak evidence of a geometric indentation.
        gray = g[4].rgb.max(2).T.astype(float)
        interior = nd.binary_erosion(
            (top < n) & ~(layers[:, :cut] > 0).any(1), iterations=int(2 * sigma)
        )
        gx, gz = np.gradient(nd.gaussian_filter(gray, 0.75))
        contrast = np.hypot(gx, gz) / np.maximum(gray, 80)
        strong = (contrast > 0.094) & interior
        lab, num = nd.label(strong, np.ones((3, 3)))
        strong &= np.bincount(lab.ravel())[lab] > width * 0.08
        rgb = g[4].rgb.transpose(1, 0, 2).astype(float)
        pigment = rgb / np.maximum(rgb.sum(2, keepdims=True), 1)
        if (
            width * 0.6 < strong.sum() < 0.09 * interior.sum()
            and np.count_nonzero(
                strong & (nd.distance_transform_edt(interior) > 3 * sigma)
            )
            > width * 0.22
            and np.max(pigment[interior].std(0)) < 0.065
        ):
            dist = nd.distance_transform_edt(~strong)
            recess = np.exp(-dist / (1.45 * sigma)) * sigma * 0.74
            recess = nd.gaussian_filter(recess, 0.64)
            idx = np.indices(filtered.shape, dtype="f")
            idx[1] -= recess[:, None, :] * np.clip(
                (hi - lo - idx[1]) / (sigma * 4) - 1, 0, 1
            )
            filtered = nd.map_coordinates(filtered, idx, order=1, mode="nearest")
            report["creases"] = int(strong.sum())
        # Keep a full collar around each support, including its joint.
        w = weight[None, :, None] * np.clip(
            nd.distance_transform_edt(~cover[:, 0])[:, None, :] / (2 * sigma) - 1, 0, 1
        )
        layers[:, lo:hi] += w * (filtered - layers[:, lo:hi])
        report["rounded"] = True
        return
