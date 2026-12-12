"""Fuse registered depth predictions subject to silhouette extrema on all axes."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares
from skimage.measure import marching_cubes

from ..geometry.volume import integrate, lifted, signed


def _fit(v, hull, *, preserve_jumps=False):
    size = len(hull)
    support_axes = (0, 1)
    i = np.argmax(abs(v.R[2]))
    sign = int(v.R[2, i])
    hit = hull.any(i)
    high = (size - 1) / 2 - np.argmax(np.flip(hull, i) if sign > 0 else hull, i)
    low = -(size - 1) / 2 + np.argmax(hull if sign > 0 else np.flip(hull, i), i)

    def screen(x):
        return lifted(x, v.R).squeeze(axis=i)

    depth = v.depth.astype(float)
    depth -= np.median(depth[v.mask])
    depth = integrate(v.mask, depth, v.normal, 10 / size, preserve_jumps=preserve_jumps)
    pred = screen(depth)
    # Orthogonal silhouettes give the maximum depth per scanline along both axes.
    pairs = []
    for j in support_axes:
        valid = hit.sum(j) > 5
        a = np.where(hit, pred, -np.inf).max(j)[valid]
        b = np.where(hit, high, -np.inf).max(j)[valid]
        if len(a) and np.ptp(b) > 1:
            pairs.append((a, b))

    def residual(x):
        return np.r_[
            np.concatenate([a * x[0] + x[1] - b for a, b in pairs]),
            np.full(20, 10 * (x[0] - 1)),
        ]

    offset = np.median(high[hit] - pred[hit])
    if pairs:
        scale, offset = least_squares(
            residual,
            [1, np.clip(offset, -size, size)],
            loss="soft_l1",
            f_scale=2,
            bounds=([0.45, -size], [2, size]),
        ).x
    else:
        scale = 1.0
        offset = np.percentile(high[hit] - pred[hit], 5)
    cap = pred * scale + offset
    # Match measured maxima only near support contacts. Diffuse residuals
    # locally so separate parts at the same height can move independently.
    for _ in range(3):
        rhs = np.zeros_like(cap)
        weight = np.zeros_like(cap)
        for j in support_axes:
            peak = np.where(hit, cap, -size).max(j, keepdims=True)
            target = np.where(hit, high, -size).max(j, keepdims=True)
            active = hit & (high >= target - 1)
            strength = np.where(active, np.exp(np.minimum(0, (cap - peak) / 4)), 0)
            rhs += strength * np.clip(target + 0.4 - peak, -12, 12)
            weight += strength
        blur = size * 0.036
        cap += nd.gaussian_filter(rhs, blur) / (nd.gaussian_filter(weight, blur) + 0.04)
    cap = np.clip(cap, low, high + 0.5)
    return np.expand_dims(cap.astype("f"), i), np.arange(size, dtype="f").reshape(
        [size if k == i else 1 for k in range(3)]
    ) * sign - sign * (size - 1) / 2


def construct_support(
    views,
    size,
    topology=None,
    *,
    occlusion=False,
    bilateral=False,
    stable=False,
    coverage=False,
    bridge=None,
    limbs=None,
    trace=None,
    contacts=None,
):
    if any(v.normal is None or v.depth is None for v in views):
        raise ValueError("Support fusion requires depth and normals for every view")
    field = np.full((size,) * 3, 3, dtype="f")
    for v in views:
        np.minimum(field, lifted(signed(v.mask), v.R), out=field)
    inside = field > 0
    if not inside.any():
        raise ValueError("No overlap in registered silhouettes")
    total = np.zeros_like(field)
    weights = np.zeros_like(field)
    limit = np.full_like(field, 3)
    pairs = {}
    for v in views:
        cap, z = _fit(v, inside)
        axis = int(np.argmax(abs(v.R[2])))
        pairs.setdefault(axis, {})[int(v.R[2, axis])] = (cap, z)
        gap = cap - z
        conf = lifted(np.clip(v.normal[:, :, 2], 0, 1).astype("f"), v.R)
        rim = lifted(
            np.minimum(1, nd.distance_transform_edt(v.mask) / 4).astype("f"), v.R
        )
        # Surface-facing cameras with reliable foreground take precedence.
        # Suppress observations far behind first hit. Bound free space separately.
        d = gap * np.maximum(0.25, conf)
        w = (0.05 + conf * conf) * rim * np.clip((9 - d) / 6, 0, 1)
        total += w * np.clip(d, -5, 5)
        weights += w
        np.minimum(limit, gap + 2 + (1 - conf) * 5, out=limit)
    blended = total / np.maximum(weights, 0.001)
    field = np.minimum(field, np.minimum(limit, np.where(weights > 0.001, blended, 3)))
    field = nd.gaussian_filter(np.clip(field, -3, 3), 0.92)
    if coverage == "local":
        labels, count = nd.label(field > 0)
        if count != 2:
            raise ValueError("Expected two regions")
        sizes = np.bincount(labels.ravel())[1:]
        if sizes.min() > 0.05 * sizes.sum():
            raise ValueError("Ambiguous separated geometry")
        minor = labels == sizes.argmin() + 1
        reach = nd.gaussian_filter(
            nd.binary_dilation(minor, iterations=max(5, round(size / 16))).astype("f"),
            1.0,
        )
        field += reach * (cover(field, inside) - field)
    elif coverage:
        field = cover(field, inside)
    for axis in range(3):
        plane = np.swapaxes(field, 0, axis)
        plane[[0, -1]] = -1
    if bilateral:
        field = 0.5 * (field + field[::-1])
    if limbs is not None:
        from .limbs import rebuild

        rebuild(field, views, limbs)
    if contacts is not None:
        from .correspondence import trace as fit_contacts

        fit_contacts(field, contacts)
    if trace is not None:
        from ..geometry.legtrace import modify

        modify(field, trace)
    if coverage or bilateral or stable or limbs is not None:
        field = np.copysign(np.maximum(abs(field), 0.002), field)
    if field.max() <= 0:
        raise ValueError("No solid survived support fusion")
    if bridge is not None:
        from ..mesh.topology import reconnect

        pts, f, bridge["connection"] = reconnect(field, inside)
    else:
        pts, f, *_ = marching_cubes(field, 0, allow_degenerate=False)
    if topology is not None:
        from ..mesh.topology import recover

        pts, f, topology["topology"] = recover(
            field, inside, pairs, pts, f, update_field=occlusion
        )
        if occlusion:
            from .occlusion import carve

            pts, f, topology["occlusion"] = carve(
                field, views, inside, pairs, pts, f, _fit
            )
    pts = pts.astype(float) - (size - 1) / 2
    a, b, c = pts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return pts, f.astype(np.int32)


def cover(field, inside):
    # Residual projected support deficits, in signed field units.
    # Require a margin inside broad cross-sections, less at grazing rays.
    gain = np.zeros_like(field)
    for axis in range(3):
        peak = np.where(inside, field, -4).max(axis)
        rays = inside.any(axis)
        depth = nd.distance_transform_edt(rays)
        shortfall = np.clip(np.minimum(depth * 0.55, 1.7) - peak, 0, 2.2) * rays
        smooth = nd.gaussian_filter(shortfall, 1.25) / np.maximum(
            0.12, nd.gaussian_filter(rays.astype("f"), 1.25)
        )
        deficit = 0.6 * shortfall + 0.4 * smooth
        np.maximum(gain, np.expand_dims(deficit, axis), out=gain)
    # Preserve the boundary set by background rays.
    offset = nd.gaussian_filter(gain * inside, 0.73)
    return np.where(inside, field + offset, np.minimum(field, -0.23))
