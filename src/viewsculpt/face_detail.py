"""Evidence from aligned colour and alpha for rounded panel interiors."""

import numpy as np
from scipy import ndimage as nd

from .stereo_relief import aligned_face, stereo_recess


def print_patch(rgb):
    # Allow one sharply separated, chromatically distinct ink on a flat field.
    background = np.median(rgb, axis=0)
    ink = rgb[np.max(abs(rgb.astype(float) - background), axis=1) > 4]
    if not 16 <= len(ink) <= len(rgb) * 0.18 or np.ptp(ink, axis=0).max() > 2:
        return False
    colors = np.stack([background, ink.mean(0)])
    if colors.max(1).min() < 12:
        return False
    chroma = colors / colors.sum(1, keepdims=True)
    return np.linalg.norm(chroma[0] - chroma[1]) > 0.13


def opening(p, vs, cut):
    q = vs[0].mask[:cut]
    hole = nd.binary_fill_holes(q) & ~q
    if not hole.any() or not np.array_equal(q, vs[2].mask[:cut, ::-1]):
        return
    y, x = np.nonzero(hole)
    w, h = np.ptp(x) + 1, np.ptp(y) + 1
    if min(w, h) < 10:
        return
    mid = (len(vs[0].mask) - 1) / 2
    depth = p[5] + p[6]
    if abs(p[8]) <= 0.004:
        if w * h - len(x) > min(16, 0.02 * w * h):
            return
        c = np.cos(p[7])
        center = np.array(
            [
                ((x.min() + x.max()) / 2 - mid - p[0]) / c,
                mid - (y.min() + y.max()) / 2 - p[1],
                0.0,
            ]
        )
        half = np.array([(w / 2 + depth * abs(np.sin(p[7]))) / c, h / 2, depth + 2])
    else:
        # The visible aperture is the intersection of front and back
        # rectangles. Undo the shear before restoring both occluded rims.
        cy, cp = np.cos(p[7:])
        sy, sp = np.sin(p[7:])
        yy = mid - y - p[1]
        xx = x - mid - p[0] + sy * sp / cp * yy
        width = len(x) / h
        if width < 10 or abs(np.ptp(xx) - width) > 1.4:
            return
        cx = (xx.min() + xx.max()) / 2
        if (abs(xx - cx) > width / 2 + 0.65).any():
            return
        center = np.array([cx / cy, (yy.min() + yy.max()) / (2 * cp), 0.0])
        half = np.array(
            [
                (width / 2 + depth * abs(sy) / cp) / cy,
                (h / 2 + depth * abs(sp)) / cp,
                depth + 2,
            ]
        )
    if (abs(center[:2]) + half[:2] > p[3:5] - 2).any():
        return
    return center, half


def recess(p, vs):
    """Use the floor boundary if a shadow splits the visible wall band."""
    direct = _recess(p, vs, False)
    inner = _recess(p, vs, True)
    if direct is None:
        if inner is not None:
            return inner

        return stereo_recess(p, vs)
    if inner is not None:
        # Both depths have two half-pixel edge uncertainties. A longer
        # wall confirmed from the flat floor can bridge a clipped band.
        gap = 2 * (inner[1][2] - direct[1][2])
        if gap * np.cos(p[7]) / np.cos(p[8]) > 2:
            return inner
    return direct


def floor_edge(profile, side, lip, span, rows, scale):
    """Trace a wall from its flat floor when the outside is not uniform."""
    j = round(lip)
    start = round(lip - span * 0.72)
    if start < 1 or j - start < 10:
        return
    floor = profile[start : start + 4]
    if np.ptp(floor) > 2:
        return
    dif = abs(profile[start : j + 1] - np.median(floor))
    strong = dif.max()
    if strong < max(7, scale * 12):
        return
    hit = np.flatnonzero(dif > max(3, 0.13 * strong))
    if (
        len(hit) < 3
        or hit[0] < 4
        or (
            hit[-1] + start < lip - 2
            and np.ptp(profile[start + hit[0] : start + hit[-1] + 1]) < 5
        )
    ):
        return
    left = start + hit[0]
    right = start + hit[-1]
    # At grazing illumination the final part of the wall can clip to
    # the same shadow level as the floor. Require a full descending
    # flank and keep the unseen part shorter than the visible wall.
    if right < lip - 4:
        flank = dif[hit[0] : hit[-1] + 2]
        if (
            lip - right > right - left + 1
            or len(flank) < 6
            or np.count_nonzero(np.diff(flank) < -0.1 * strong) < 3
        ):
            return
    if np.diff(hit).max() > 4:
        return
    # Confirm that the wall stops at the same rows in the other camera.
    inner = side[rows, left - 1 : right + 1]
    peak = np.ptp(inner, axis=1)
    if np.median(peak) < max(7, scale * 12) or np.std(inner, axis=0).mean() > 3:
        return
    for row in [rows.start - 6, rows.stop + 6]:
        # Exclude the projected lip pixel, which can mix two surfaces.
        outside = side[row, left - 1 : min(right + 1, j)]
        if np.ptp(outside) > max(12, 0.5 * strong) and np.max(
            abs(np.diff(outside))
        ) > max(6, 0.35 * strong):
            return
    # Interpolate the inner edge of a bevel between the first response
    # and half contrast. Skip the correction for a weak or clipped peak.
    edge = left - 0.5
    if strong > 24 and right >= lip - 4:
        i = int(np.argmax(dif >= 0.5 * strong))
        rise = dif[i] - dif[i - 1]
        if rise > 0:
            crossing = start + i - (dif[i] - 0.5 * strong) / rise
            edge = max(edge, min(edge + 1.5, crossing))
    return edge


def _recess(p, vs, from_floor):
    """Require matching horizontal lips and a finite side-wall stripe.

    Work in a mirrored frame for negative yaw. Estimate depth from the
    grazing view where the projected depth is largest.
    """
    aligned = aligned_face(p, vs)
    if aligned is None:
        return
    f, side, u, v, w, h, c, s, cp, sp, sign = aligned
    n = len(f)
    mid = (n - 1) / 2
    dz = p[5] + p[6]

    def peak(line, a, b):
        lo, hi = round(a), round(b)
        if lo < 1 or hi >= n or hi - lo < 3:
            raise ValueError
        delta = abs(np.diff(line[lo : hi + 1]))
        return lo + delta.argmax() + 0.5, delta.max()

    try:
        vertical = np.median(f[:, round(u - 0.22 * w) : round(u + 0.22 * w)], axis=1)
        y0, a = peak(vertical, v - h + 1, v - 0.22 * h)
        y1, b = peak(vertical, v + 0.22 * h, v + h - 1)
        rows = slice(int(y0) + 3, int(y1) - 2)
        line = np.median(f[rows], axis=0)
        x0, d = peak(line, u - w + 1, u - 0.25 * w)
        x1, e = peak(line, u + 0.25 * w, u + w - 1)
    except ValueError:
        return
    # Scale contrast by the illuminated part of the panel. One of the
    # horizontal rims can have weak contrast in directional lighting.
    scale = max(0.25, np.percentile(f[rows, round(u - w) : round(u + w)], 99) / 180)
    if from_floor:
        if max(a, b) < max(7, 8 * scale) or d < max(5, 8 * scale):
            return
        weak = min(a, b) < max(2, 3 * scale)
        if weak:
            # A clipped highlight or shadow can erase a complete rim.
            # Infer its row from the length of the visible near wall.
            if d < max(18, 24 * scale) or max(a, b) < 10:
                return
            k = int(x0)
            g = np.ptp(f[:, k - 2 : k + 4], axis=1)
            region = g > max(7, 0.25 * np.median(g[rows]))
            yc = round(v)
            if not region[yc]:
                return
            lo = yc
            hi = yc
            while lo > 0 and region[lo - 1]:
                lo -= 1
            while hi < n - 1 and region[hi + 1]:
                hi += 1
            if hi - lo < 14 or lo < v - h or hi > v + h:
                return
            if a < b:
                if abs(hi - y1) > 5:
                    return
                y0 = lo - 0.5
            else:
                if abs(lo - y0) > 5:
                    return
                y1 = hi + 0.5
            rows = slice(int(y0) + 3, int(y1) - 2)
        if e < max(3, 4 * scale):
            # Both horizontal lips have to end at the same column even if
            # the vertical edge has almost no contrast.
            stops = []
            for y in (int(y0), int(y1)) if not weak else (int(y1 if a < b else y0),):
                band = np.diff(f[y - 2 : y + 4], axis=0)
                ref = np.median(
                    band[:, round(u - 0.15 * w) : round(u + 0.15 * w)], axis=1
                )
                if np.linalg.norm(ref) < 3:
                    return
                match = ref @ band / (ref @ ref)
                left = round(u + 0.22 * w)
                off = np.flatnonzero(match[left : round(u + w)] < 0.55)
                if len(off) < 2:
                    return
                stops.append(left + off[0] - 0.5)
            if np.ptp(stops) > 4:
                return
            x1 = np.mean(stops)
        if min(y1 - y0, x1 - x0) < 14:
            return
    elif (
        min(a, b) < 12 * scale
        or max(a, b) < 22 * scale
        or d < 20 * scale
        or e < 4 * scale
        or min(y1 - y0, x1 - x0) < 14
    ):
        return
    # Right lip in the grazing view. A simple print has no wall extending
    # inward from that lip. Check the strip ends at both horizontal rims.
    lip = mid + p[2] + s * (x1 - u) / c + c * cp * dz
    j = round(lip)
    if j < 12 or j + 4 >= n or y0 < 5 or y1 > n - 6:
        return
    profile = np.median(side[rows], axis=0)
    if from_floor:
        edge = floor_edge(profile, side, lip, (x1 - x0) * s / c, rows, scale)
        if edge is None:
            return
        depth = (lip - edge) * cp / c
    else:
        outside = profile[j + 1 : j + 4].mean()
        contrast = abs(profile - outside)
        local = contrast[max(0, j - int(1.7 * dz)) : j + 1]
        if local.max() < 18 * scale:
            return
        stripe = contrast > max(6 * scale, 0.18 * local.max())
        end = np.flatnonzero(stripe[: j + 1])
        if not len(end):
            return
        r = end[-1]
        # Trace a gradual shoulder from the high-contrast wall to the lip.
        # Stop at a contrast reversal, plateau or background-level difference.
        strong = r
        while (
            r < j
            and abs(profile[r + 1] - outside) > 5 * scale
            and (profile[r] - profile[r + 1]) * (profile[r + 1] - outside) > 0
        ):
            r += 1
        if abs(r + 0.5 - lip) > 4:
            return
        start = strong
        while start and stripe[start - 1]:
            start -= 1
        if start < 1 or strong - start < 2:
            return
        # A bevel can shade into its surroundings before the projected lip.
        # Follow the shoulder to bound the visible extent of the wall.
        edge = start - 0.5
        wall = profile[start : strong + 1]
        if wall.mean() > outside:
            # A bright wall can light up the fillet on the floor. Bracket the
            # tangent between onset and half contrast on the rising flank.
            half_contrast = outside + (wall.max() - outside) * 0.5
            i = start + int(np.argmax(wall >= half_contrast))
            rise = profile[i] - profile[i - 1]
            if i > start and rise > 0:
                crossing = i - (profile[i] - half_contrast) / rise
                edge = (edge + min(crossing, start + 1.5)) * 0.5
        depth = (min(lip, r + 3.5) - edge) * cp / c
    if not 3 <= depth < 1.65 * dz:
        return
    # Exclude the visible vertical wall from the flat-floor test. The
    # floor moves up by sin(pitch)*depth in image rows.
    dy = int(np.ceil(abs(sp) * depth))
    floor_rows = slice(
        rows.start + (dy if sp < 0 else 0), rows.stop - (dy if sp > 0 else 0)
    )
    field = f[floor_rows, int(x0) + 6 : int(x1) - 4]
    if field.size < 100 or np.std(field) > 2:
        return
    if not from_floor:
        for row in [int(y0) - 3, int(y1) + 4]:
            if np.ptp(side[row, start - 1 : strong + 1]) > 12:
                return
    # Reject a stripe occupying the entire foreshortened rectangle,
    # which is consistent with a painted face rather than a side wall.
    span = (x1 - x0) * s / c
    if depth * c > span - 2:
        return
    # Locate the outside edge of the near wall. The largest derivative
    # can be at its junction with the floor, particularly at high yaw.
    gradient = abs(np.diff(line))
    k = int(x0)
    width = int(np.ceil(depth * s + 1))
    candidates = np.flatnonzero(
        gradient[max(0, k - width) : k + 1] > max(6 * scale, 0.15 * d)
    )
    if len(candidates):
        x0 = max(0, k - width) + candidates[0] + 0.5
    center = np.array(
        [sign * ((x0 + x1) / 2 - u) / c, (v - (y0 + y1) / 2) / cp, dz + (2 - depth) / 2]
    )
    half = np.array([(x1 - x0) / 2 / c, (y1 - y0) / 2 / cp, (depth + 2) / 2])
    if (abs(center[:2]) + half[:2] > p[3:5] - 1).any():
        return
    return center, half
