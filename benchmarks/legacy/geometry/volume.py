"""Build a signed implicit field, positive in the object, in pixel units."""

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from skimage.measure import marching_cubes


def signed(m):
    return (
        nd.distance_transform_edt(m)
        - nd.distance_transform_edt(~m)
        + np.where(m, -0.5, 0.5)
    )


def integrate(mask, prior, normal, anchor, *, preserve_jumps=False):
    # Screened Poisson integration with no links across holes or disjoint islands.
    if normal is None:
        return prior
    ids = np.full(mask.shape, -1, int)
    ids[mask] = np.arange(mask.sum())
    p = normal[:, :, :2] * [-1, 1] / np.maximum(normal[:, :, 2:], 0.34)
    rows = []
    cols = []
    weights = []
    targets = []
    for ax in (0, 1):
        a, b = (
            (np.s_[:-1, :], np.s_[1:, :]) if ax == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        )
        keep = mask[a] & mask[b]
        c = np.minimum(normal[a][:, :, 2], normal[b][:, :, 2])
        w = np.clip((c - 0.05) / 0.45, 0.02, 1)[keep]
        slope = ((p[a][:, :, 1 - ax] + p[b][:, :, 1 - ax]) * 0.5)[keep]
        if preserve_jumps:
            # The normal describes a single surface, not a step between surfaces.
            jump = (prior[b] - prior[a])[keep]
            slope = np.where(abs(jump - slope) > 6, jump, slope)
        rows.append(ids[a][keep])
        cols.append(ids[b][keep])
        weights.append(w)
        targets.append(slope)
    i, j, w, d = map(np.concatenate, (rows, cols, weights, targets))
    n = int(mask.sum())
    A = coo_matrix((-np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A += diags(-np.asarray(A.sum(axis=1)).ravel() + anchor**2)
    rhs = np.bincount(j, w * d, minlength=n) - np.bincount(i, w * d, minlength=n)
    z = prior.copy()
    result, code = cg(
        A, rhs + anchor**2 * prior[mask], x0=prior[mask], rtol=1e-5, maxiter=320
    )
    if code < 0 or not np.isfinite(result).all():
        raise ValueError("Depth integration failed")
    z[mask] = result
    return z


def estimate(view, thickness):
    m = view.mask
    n = len(m)
    d = np.maximum(0, signed(m))
    r = float(d.max())
    # Round silhouette boundaries, including holes, without closing them.
    base = (
        nd.gaussian_filter(np.sqrt(d * (2 * r - d)), max(0.65, r * 0.042)) * thickness
    )
    base *= np.clip(d / 2, 0, 1)
    prior = base.copy()
    flat = False
    if view.normal is not None:
        flat = np.mean(view.normal[m, 2] > 0.95) > 0.48
    if flat:
        base = np.minimum(r * 0.29 * thickness, d * 8)
    rounded = False
    if not flat and view.normal is not None:
        gy, gx = np.gradient(base)
        predicted = np.stack([-gx, gy, np.ones_like(gx)], -1)
        predicted /= np.linalg.norm(predicted, axis=2, keepdims=True)
        rounded = np.median((predicted[m] * view.normal[m]).sum(1)) > np.cos(
            np.deg2rad(18)
        )
    shape = base
    if view.depth is not None:
        z = view.depth
        lo, hi = np.percentile(z[m], [1, 99])
        depth = np.clip(z, lo, hi) - hi
        depth *= min(1, n * 0.78 / max(hi - lo, 1))
        scale = max(float(base.max()), (hi - lo) * 0.52)
        # Preserve long-range curvature on forms consistent with the silhouette.
        shape = depth + scale
        prior = base if rounded else 0.16 * base + 0.84 * shape
    if view.normal is not None or view.depth is not None:
        prior = integrate(
            m,
            prior,
            view.normal,
            (20 if rounded else 10) / n if view.depth is not None else 5 / n,
        )
        from .radial import radial

        profile = radial(view)
        if flat and profile is None:
            from .radial import planar

            fixed = planar(view)
            if fixed is not None and fixed.ndim == 2:
                from ..inputs.images import unit

                prior = fixed
                gy, gx = np.gradient(prior)
                view.normal = unit(np.dstack([-gx, gy, np.ones_like(gy)]))
            elif fixed is not None:
                view.normal = fixed
                prior = integrate(m, prior, fixed, 4 / n)
        if profile is not None:
            y, x = np.where(m)
            r = np.hypot(x - x.mean(), y - y.mean())
            bins = np.rint(r).astype(int)
            avg = np.bincount(bins, prior[m]) / np.maximum(1, np.bincount(bins))
            prior[m] = profile[m] + 0.82 * (
                prior[m] - np.interp(r, np.arange(len(avg)), avg)
            )
            gy, gx = np.gradient(prior)
            corrected = np.stack([-gx, gy, np.ones_like(gy)], axis=2)
            corrected /= np.linalg.norm(corrected, axis=2, keepdims=True)
            from ..inputs.images import unit

            view.normal = unit(0.8 * corrected + 0.2 * view.normal)
        # An inward-sloping, non-planar cavity should not inherit the
        # thickness of a convex ball simply because its silhouette is wide.
        if not flat and view.depth is not None and np.std(prior[m]) > 0.1:
            interior = d[m]
            if interior.std() > 0 and np.corrcoef(interior, prior[m])[0, 1] < -0.32:
                span = np.ptp(np.percentile(prior[m], [2, 98]))
                ratio = np.clip((hi - lo) / max(span, 1), 1, 1.42)
                prior = prior + (ratio - 1) * nd.gaussian_filter(prior, n * 0.012)
                radius = min(
                    r * thickness, max(0.25 * r, span * ratio * 0.91) * thickness
                )
                base = radius * np.sqrt(np.clip(d * (2 * r - d) / r**2, 0, 1))
        prior += float(base.max()) - np.percentile(prior[m], 97)
    return np.clip(prior, -0.46 * n, 0.46 * n), base


def lifted(a, R):
    # Broadcast a (row,column) image into a grid ordered as X,Y,Z.
    axes = np.argmax(abs(R), axis=1)
    if R[0, axes[0]] < 0:
        a = a[:, ::-1]
    if R[1, axes[1]] > 0:
        a = a[::-1]
    return a[:, :, None].transpose(np.argsort([axes[1], axes[0], axes[2]]))


def construct(
    views,
    n,
    thickness,
    carve,
    *,
    branches=None,
    elliptic=None,
    posts=None,
    linear=False,
):
    primary = 2 if branches is None else branches["axis"]
    axis = np.arange(n, dtype="f") - (n - 1) / 2
    independent = len({int(np.argmax(abs(v.R[2]))) for v in views}) > 1
    field = np.full((n, n, n), n, dtype="f")

    def intersect(b):
        np.minimum(field, b, out=field)

    for view in views:
        distance = signed(view.mask).astype("f")
        if linear:
            from .linear_edges import correct

            correct(distance, view.mask)
        intersect(lifted(distance, view.R))
    if not np.any(field > 0):
        raise ValueError(
            "No overlapping volume. Check calibration and view directions."
        )
    limits = []
    for view in views:
        i = int(np.argmax(abs(view.R[2])))
        sign = int(view.R[2, i])
        z = axis.reshape([n if j == i else 1 for j in range(3)]) * sign
        if independent and (i != primary or not carve):
            continue
        front, base = estimate(view, thickness)
        if independent:
            if not carve or (view.normal is None and view.depth is None):
                continue
            # Anchor predicted depth to the outer support of the other silhouettes.
            seen = np.any(field > 0, axis=i)
            hi = (n - 1) / 2 - np.argmax(
                np.flip(field, axis=i) > 0 if sign == 1 else field > 0, axis=i
            )
            lo = -(n - 1) / 2 + np.argmax(
                field > 0 if sign == 1 else np.flip(field, axis=i) > 0, axis=i
            )

            def screen(x):
                return np.broadcast_to(lifted(x, view.R), field.shape).take(0, axis=i)

            predicted = screen(front)
            if i == 0:
                seen, hi, lo, predicted = seen.T, hi.T, lo.T, predicted.T
            rowmax = np.max(np.where(seen, predicted, -np.inf), axis=0)
            anchor = np.max(np.where(seen, hi, -n), axis=0)
            valid = seen.any(axis=0)
            offset = np.median(anchor[valid] - rowmax[valid])
            error = np.where(valid, anchor - rowmax - offset, 0)
            sigma = max(1.0, n / 108)
            correction = nd.gaussian_filter1d(error, sigma) / np.maximum(
                0.01, nd.gaussian_filter1d(valid.astype(float), sigma)
            )
            # A flat side profile provides a global thickness, not a
            # row-wise upper bound to be reached by every raised detail.
            if (
                np.percentile(anchor[valid], 90) - np.percentile(anchor[valid], 10)
                < n * 0.045
            ):
                correction *= 0.12
            cap = predicted + offset + correction[None, :]
            # For narrow, disconnected runs, a full extrusion would weld
            # limbs to the torso in profile. Bound their local diameter.
            if (
                view.normal is not None
                and np.mean(view.normal[view.mask, 2] > 0.95) < 0.48
            ):
                local = cap.copy()
                gate = np.zeros_like(cap)
                for col in np.where(valid)[0]:
                    xs = np.where(seen[:, col])[0]
                    spans = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
                    large = max(map(len, spans))
                    for run in spans:
                        width = len(run)
                        if width < 3:
                            continue
                        mid = run.mean()
                        section = np.sqrt(
                            np.maximum(0, 1 - ((run - mid) / (0.5 * width)) ** 2)
                        )
                        weight = np.clip((0.24 * n - width) / (0.15 * n), 0, 1)
                        base = 0.5 * (hi[run, col] + lo[run, col])
                        half = (hi[run, col] - lo[run, col]) * 0.5
                        # Retain curvature/creases from supplied maps while fitting profile support.
                        peak = cap[run, col].max()
                        is_minor = width < 0.65 * large
                        smooth = nd.gaussian_filter1d(cap[run, col], max(1, width / 8))
                        if is_minor:
                            extent = np.minimum(0.61 * width, half)
                            top = base + extent + 0.32 * (peak - base - extent)
                            section_depth = top - extent * (1 - section)
                        else:
                            section_depth = hi[run, col] - half * (1 - section)
                        local[run, col] = section_depth + cap[run, col] - smooth
                        gate[run, col] = weight * (0.84 if is_minor else 0.54)
                cap += nd.gaussian_filter(gate * (local - cap), (0.6, 1.4))

            cap = np.minimum(
                hi, np.maximum(lo + np.minimum(2.0, 0.65 * (hi - lo)), cap)
            )
            cap = hi - (hi - cap) * carve
            if i == 0:
                cap = cap.T
            limits.append((np.expand_dims(cap.astype("f"), i), z))
        else:
            # For a single view, taper the inferred back wall to the visible rim.
            radius = np.maximum(1.35, base)
            front = carve * front + (1 - carve) * base
            front = np.maximum(front, 1.3 - base) if len(views) > 1 else front
            limits.append((lifted(front.astype("f"), view.R), z))
            if len(views) == 1:
                rear = np.minimum(-radius, front - np.maximum(1.65, 0.55 * base))
                limits.append((lifted(-rear.astype("f"), view.R), -z))
    if independent and len(limits) == 2:
        a, b = limits[0][0], limits[1][0]
        gap = np.maximum(0, 2.4 - a - b) * 0.5
        a += gap
        b += gap
    for cap, z in limits:
        intersect(cap - z)
    if posts is not None:
        from .paired_posts import carve as constrain_posts

        constrain_posts(field, views, posts)
    np.clip(field, -3, 3, out=field)
    field = nd.gaussian_filter(field, 0.92 if independent else 0.64)
    for i in range(3):
        for j in [0, n - 1]:
            sl = [slice(None)] * 3
            sl[i] = j
            field[tuple(sl)] = -1
    if elliptic is not None:
        from .elliptic import round_slices

        elliptic["layers"] = round_slices(field, elliptic)
    if posts:
        from .curved_parts import refine

        refine(field, views, posts)
        from .underframe import refine as frame

        frame(field, views, posts)
    if field.max() <= 0:
        raise ValueError("No solid survived. Increase resolution or check masks.")
    if branches is not None:
        from ..fusion.branches import shrink

        v, f = shrink(field, branches)
    else:
        v, f, _, _ = marching_cubes(field, 0, allow_degenerate=False)
    v = v.astype(float) - (n - 1) / 2
    f = f.astype(np.int32)
    a, b, c = v[f.T]
    if np.sum(a * np.cross(b, c)) < 0:
        f = f[:, ::-1].copy()
    return v, f
