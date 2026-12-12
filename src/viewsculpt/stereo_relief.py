"""Signed parallax on upright, aligned orthographic faces under shared light."""

from typing import NamedTuple

import numpy as np
from scipy import ndimage as nd


def plane_depth(front, side, bounds, origin, scale, slope, limit):
    """Sweep parallel planes and require independent support in both halves."""
    x0, x1, y0, y1 = bounds
    # Keep the floor area visible in both cameras for shallow pockets.
    x = np.arange(round(x0 + 0.35 * (x1 - x0)), round(x0 + 0.76 * (x1 - x0)))
    y = np.arange(round(y0 + 0.22 * (y1 - y0)), round(y1 - 0.22 * (y1 - y0)))
    if min(len(x), len(y)) < 10:
        return
    patch = front[np.ix_(y, x)]
    if np.mean(np.ptp(patch, axis=1)) < 0.5:
        return
    depths = np.arange(-limit, limit, 0.25)
    # At fixed front x and y, unit displacement along the local normal
    # corresponds to 1 / (cos(yaw)*cos(pitch)) pixels in the side view.
    col = origin + slope * x[None, :] - depths[:, None] / scale
    if col.max() >= len(side) - 1 or col.min() < 0:
        return
    lo = col.astype(int)
    w = col - lo
    stripe = side[y]
    # Bound memory on larger square inputs.
    if stripe.shape[0] * lo.size > 2500000:
        return
    projected = stripe[:, lo] * (1 - w) + stripe[:, lo + 1] * w
    residual = abs(projected - patch[:, None, :])
    estimates = []
    for part in np.array_split(residual, 2, axis=0):
        costs = part.mean(axis=(0, 2))
        i = costs.argmin()
        depth = depths[i]
        if i == 0 or i == len(depths) - 1 or abs(depth) < 3:
            return
        null = costs[abs(depths) < 1.5].min()
        rival = costs[abs(depths - depth) > 2].min()
        if costs[i] > 0.9 or costs[i] > 0.55 * null or rival < costs[i] + 0.06:
            return
        estimates.append(depth)
    if np.ptp(estimates) <= 1.25:
        return float(np.mean(estimates))


def rim_depth(front, side, bounds, origin, scale, slope):
    """Estimate wall depth from the projected lip and grazing-view floor.

    The front boundary occludes the floor edge. Its lateral position
    belongs to the lip, so a shift on the wall projects by cos(yaw),
    unlike the disparity of a point visible from both cameras.
    """
    x0, x1, y0, y1 = bounds
    x = round((x0 + x1) / 2)
    z = round(origin + slope * x)
    if min(x, z) < 6 or z + 6 >= len(side):
        return
    start = np.median(front[:, x - 4 : x + 5], axis=1)
    target = np.median(side[:, z - 3 : z + 4], axis=1)
    center = round((y0 + y1) / 2)
    floor = np.median(start[center - 3 : center + 4])
    estimates = []
    for y, direction in [(int(y0), 1), (int(y1), -1)]:
        hits = []
        for k in range(7):
            row = y + direction * k
            ref = start[row]
            if abs(ref - floor) < 12 or abs(target[row] - ref) > 3:
                continue
            edges = []
            for image, begin in [(front, x), (side, z)]:
                change = abs(image[row, begin:] - ref) > max(5, 0.12 * abs(ref - floor))
                exits = np.flatnonzero(change[:-1] & change[1:])
                if not len(exits) or exits[0] < 3:
                    break
                edges.append(begin + exits[0] - 0.5)
            if len(edges) == 2 and abs(edges[0] - x1) < 5:
                hits.append(
                    (origin + slope * edges[0] - edges[1]) * scale * (1 + slope * slope)
                )
        if len(hits) >= 2:
            estimates.append(float(np.median(hits)))
    if estimates and np.ptp(estimates) < 3:
        return float(np.mean(estimates))


def stereo_recess(p, vs):

    aligned = aligned_face(p, vs)
    if aligned is None:
        return
    front, side, u, v, w, h, c, s, cp, sp, sign = aligned
    dz = p[5] + p[6]
    mid = (len(front) - 1) / 2
    origin = mid + p[2] + c * cp * dz - s * u / c
    vertical = np.median(front[:, round(u - 0.18 * w) : round(u + 0.18 * w)], axis=1)

    def peak(line, lo, hi):
        lo, hi = round(lo), round(hi)
        if lo < 4 or hi > len(line) - 5 or hi - lo < 4:
            raise ValueError
        g = abs(np.diff(line[lo : hi + 1]))
        return lo + g.argmax() + 0.5, g.max()

    try:
        y0, a = peak(vertical, v - h + 1, v - 0.2 * h)
        y1, b = peak(vertical, v + 0.2 * h, v + h - 1)
        horizontal = np.median(front[round(v - 0.18 * h) : round(v + 0.18 * h)], axis=0)
        x0, d = peak(horizontal, u - w + 1, u - 0.2 * w)
        x1, e = peak(horizontal, u + 0.2 * w, u + w - 1)
    except ValueError:
        return
    if max(a, b) < 4 or d < 2:
        return
    if min(a, b) < 2 or e < 2:
        if d < 15 or max(a, b) < 20:
            return
        k = int(x0)
        wall = np.ptp(front[:, k - 2 : k + 4], axis=1)
        labels, _ = nd.label(wall > max(6, 0.18 * wall[round(v)]))
        idx = labels[round(v)]
        if not idx:
            return
        rows = np.flatnonzero(labels == idx)
        if min(a, b) < 2:
            if a < b:
                y0 = rows[0] - 0.5
            else:
                y1 = rows[-1] + 0.5
        if e < 2:
            k = int(y0 if a > b else y1)
            band = front[k - 4 : k + 5]
            ref = vertical[k - 4 : k + 5]
            change = abs(band - ref[:, None]).max(0)
            stops = np.flatnonzero(change[round(u) :] > 0.25 * max(a, b))
            if not len(stops):
                return
            x1 = round(u) + stops[0] - 0.5
    if min(y1 - y0, x1 - x0) < 20:
        return
    bounds = x0, x1, y0, y1
    depth = plane_depth(front, side, bounds, origin, c * cp, s / c, 1.65 * dz)
    if depth is None:
        depth = rim_depth(front, side, bounds, origin, c * cp, s / c)
    if depth is None or not 3 <= depth < 1.65 * dz:
        return
    center = np.array(
        [sign * ((x0 + x1) / 2 - u) / c, (v - (y0 + y1) / 2) / cp, dz + (2 - depth) / 2]
    )
    half = np.array([(x1 - x0) / 2 / c, (y1 - y0) / 2 / cp, (depth + 2) / 2])
    if (abs(center[:2]) + half[:2] > p[3:5] - 1).any():
        return
    return center, half


def aligned_face(p, vs):
    if abs(p[8]) > 0.24 or not 0.22 < abs(p[7]) < 0.68:
        return
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    sign = 1 if p[7] > 0 else -1
    c, s = np.cos(p[7]), abs(np.sin(p[7]))
    dz = p[5] + p[6]
    pitch = p[8] if abs(p[8]) > 0.004 else 0.0
    cp, sp = np.cos(pitch), np.sin(pitch)
    u = mid + sign * p[0] - s * cp * dz
    v = mid - p[1] + sp * dz
    w, h = p[3] * c, p[4] * cp

    def align(image, factor):
        if not pitch:
            return image
        # Compare rows on the same local Y of the fitted front plane.
        # Tilt shifts X and Z in opposite directions in the two cameras.
        y, x = np.indices(image.shape)
        return nd.map_coordinates(
            image, [y, x + factor * sp * (v - y) / cp], order=1, mode="nearest"
        )

    if min(w, h) < 16:
        return
    front = vs[0].rgb[:, ::sign].astype(float)
    channel = int(front[round(v), round(u)].argmax())
    f = align(front[:, :, channel], -s)

    side = align(vs[1 if sign > 0 else 3].rgb[:, ::sign, channel].astype(float), c)
    return f, side, u, v, w, h, c, s, cp, sp, sign


class Raised(NamedTuple):
    center: np.ndarray
    half: np.ndarray


def wall_exit(side, rows, start, stop, face):
    """Locate a return to the front-face level after a shaded wall."""
    if stop - start < 7:
        return
    ends = []
    for band in np.array_split(side[rows, start : stop + 3], 2):
        line = np.median(band, axis=0)
        # A real wall has a run of different intensities before the
        # transition. Look for its exit, independent of the base gradient.
        delta = abs(line - face)
        run = np.flatnonzero(delta > max(6, 0.22 * delta.max()))
        if len(run) < 3 or run[0] > 6 or np.diff(run).max() != 1:
            return
        end = run[-1]
        if (
            end >= stop - start
            or delta[end + 2 : end + 4].max() > 6
            or delta[run].max() < 16
        ):
            return
        if np.ptp(line[max(0, end - 2) : end + 3]) < 16:
            return
        ends.append(start + end)
    if abs(ends[0] - ends[1]) <= 1:
        return np.mean(ends) + 0.5


def raised(p, vs):
    """An extrusion shows the far wall in front and near wall in profile."""
    aligned = aligned_face(p, vs)
    if aligned is None:
        return
    f, side, u, v, w, h, c, s, cp, sp, sign = aligned
    n = len(f)

    # Only use local gradients away from outer bevels.
    def edge(line, lo, hi):
        start, end = round(lo), round(hi)
        if start < 3 or end > n - 4 or end - start < 4:
            raise ValueError
        g = abs(np.diff(line[start : end + 1]))
        return start + g.argmax() + 0.5, g.max()

    try:
        col = np.median(f[:, round(u - 0.12 * w) : round(u + 0.12 * w)], 1)
        y0, a = edge(col, v - h + 1, v - 0.2 * h)
        y1, b = edge(col, v + 0.2 * h, v + h - 1)
        if min(a, b) < 6 or max(a, b) < 16 or y1 - y0 < 18:
            return
        rows = slice(int(y0) + 4, int(y1) - 3)
        line = np.median(f[rows], 0)
        x0, d = edge(line, u - w + 1, u - 0.22 * w)
        x1, e = edge(line, u + 0.22 * w, u + w - 1)
    except ValueError:
        return
    # Relative contrast can reverse with lighting. Confirm the wall in
    # the side view below instead of ordering the two front gradients.
    if d < 1 or e < 12 or np.std(line[int(x0) + 6 : int(x1) - 6]) > 3:
        return
    # The first visible front edge is the outer face. Project to the
    # horizontal coordinate in the side camera under the flat hypothesis.
    z = (n - 1) / 2 + p[2] + c * cp * (p[5] + p[6]) + (x0 - u) * s / c
    profile = np.median(side[rows], 0)
    start = round(z)
    if start < 5 or start + 12 >= n:
        return
    width = round((x1 - x0) * s / c)
    stop = min(n - 3, start + width // 2)

    def locate(shaded):
        if shaded:
            face = np.median(line[int(x0) + 6 : int(x1) - 6])
            # The far wall in the front image must have a resolved gradient.
            far = line[int(x1) - 3 : int(x1) + 5]
            if len(np.unique(far)) < 4 or np.ptp(far) < 18:
                return
            exit_x = wall_exit(side, rows, start, stop, face)
            if exit_x is None:
                return
            height = (exit_x - z) * c * cp
            if not 3 <= height < 1.3 * (p[5] + p[6]):
                return
            wall_x = round(exit_x)
        else:
            level = profile[start - 3 : start + 1]
            if np.ptp(level) > 5:
                return
            change = abs(profile - np.median(level))
            if stop - start < 7:
                return
            peak = change[start:stop].max()
            if peak < 20:
                return
            hit = np.flatnonzero(change[start:stop] > 0.18 * peak) + start
            if len(hit) < 3 or np.diff(hit).max() != 1 or hit[0] - z > 5:
                return
            end = hit[-1]
            if (
                end >= stop - 1
                or np.ptp(profile[hit]) < 12
                or len(np.unique(profile[hit])) < 3
            ):
                return
            height = (end + 0.5 - z) * c * cp
            if (
                not 3 <= height < 1.3 * (p[5] + p[6])
                or abs(len(hit) - height * c / cp) > 3
            ):
                return
            wall_x = hit[change[hit].argmax()]
        # A printed gradient can imitate either wall. Reject it if the
        # entire stripe maps onto the side image as a flat texture, allowing
        # subpixel uncertainty in the silhouette fit.
        cols = np.arange(start - 2, wall_x + 3)
        if (
            min(
                np.mean(
                    abs(
                        np.interp(x0 + (cols - z + shift) * c / s, np.arange(n), line)
                        - profile[cols]
                    )
                )
                for shift in np.linspace(-1, 1, 9)
            )
            < 5
        ):
            return
        # Both walls end at the same two rows. A constant printed stripe
        # or a stripe continuing beyond the face has no such support.
        for im, x in [(side, wall_x), (f, int(x1))]:
            g = np.ptp(im[:, x - 2 : x + 3], 1)
            if np.median(g[rows]) < 16 or max(
                g[int(y0) - 3], g[int(y1) + 4]
            ) > 0.45 * np.median(g[rows]):
                return
        xbase = x0 + height * s / cp
        # The far edge abuts the substrate. Follow its gradient to the base.
        gradient = abs(np.diff(line))
        k = int(x1)
        while k + 1 < len(gradient) and gradient[k + 1] > 0.12 * e:
            k += 1
        xright = k + 0.5
        center = np.array(
            [
                sign * ((xbase + xright) / 2 - u) / c,
                (v - (y0 + y1) / 2 + sp * height / 2) / cp,
                p[5] + p[6] + (height - 2) / 2,
            ]
        )
        half = np.array(
            [(xright - xbase) / 2 / c, (y1 - y0) / 2 / cp, (height + 2) / 2]
        )
        if min(half[:2]) < 7 or (abs(center[:2]) + half[:2] > p[3:5] - 1).any():
            return
        return Raised(center, half)

    return locate(False) or locate(True)
