"""Recover paired uprights across an occluding horizontal element."""

import numpy as np

from .sections import spans


def trace(vs, cut, width):
    front, side, back, other, top = vs
    a, b = front.mask, side.mask
    # Rasterization at a grazing edge can flip a single pixel. Match
    # the intersection used by the volume instead of growing the mask.
    opposite_a, opposite_b = back.mask[:, ::-1], other.mask[:, ::-1]
    if (a ^ opposite_a).sum() + (b ^ opposite_b).sum() > max(1, len(a) ** 2 // 8192):
        return
    a = a & opposite_a
    b = b & opposite_b
    n = len(a)
    x0 = spans(a[cut + 2])
    z0 = spans(b[cut + 2])
    if len(z0) not in (1, 2) or len(x0) != 2:
        return
    tilted = len(z0) == 2
    order = [0, 0]
    if tilted:
        # Projection onto the top must disambiguate the two pairings.
        coverage = np.array([[top.mask[j:k, i:h].mean() for j, k in z0] for i, h in x0])
        options = [
            pair for pair in ([0, 1], [1, 0]) if coverage[[0, 1], pair].min() > 0.8
        ]
        if len(options) != 1:
            return
        order = options[0]
    upper_z = z0.copy()
    z0 = z0[0]
    size = np.median(np.diff(x0))
    if not 3 <= size < 0.1 * width or not 0.5 * size <= np.ptp(z0) <= 1.6 * size:
        return
    first = cut + 2
    while (
        first < n
        and len(spans(b[first])) == len(upper_z)
        and b[first].sum() < 2 * len(upper_z) * size
    ):
        first += 1
    if first - cut < 5 or first >= n:
        return
    upper = spans(a[first - 1])
    if len(upper) != 2 or abs(upper - x0).max() > size / 2:
        return
    end = first
    while end < n:
        zs = spans(b[end])
        if len(zs) < 2 or abs(zs[0] - z0).max() > 0.5 * size:
            break
        end += 1
    # In a tilted view a projecting corner can temporarily occlude
    # even the nearest support before its silhouette separates again.
    if tilted:
        for row in range(end, min(n, first + int(0.32 * width))):
            zs = spans(b[row])
            if (
                len(zs) >= 2
                and abs(zs[0] - z0).max() <= 0.5 * size
                and a[row].sum() > 0.7 * width
            ):
                end = row + 1
    if end - first < max(6, size) or end - first > width * 0.5:
        return
    # Track the two rear supports below the intervening element.
    lower = None
    for y in range(end, min(n, end + int(width * 0.28))):
        xs, zs = spans(a[y]), spans(b[y])
        if (
            len(zs) != 2 * len(upper_z)
            or len(xs) != 4
            or abs(zs[: len(upper_z)] - upper_z).max() > size
        ):
            continue
        if np.diff(zs).max() > size * 1.6 or np.diff(xs).max() > size * 1.6:
            continue
        match = abs(upper.mean(1)[:, None] - xs.mean(1)).argmin(1)
        if len(set(match)) < 2 or abs(xs[match] - upper).max() > size:
            continue
        lower = xs[match]
        break
    if lower is None and tilted:
        # A narrow yaw can leave a front and a rear foot superposed
        # throughout. Infer the fourth span only if the inferred front
        # midpoint agrees with the perpendicular to the rear pair.
        for y in range(end, min(n, end + int(0.28 * width))):
            xs, zs = spans(a[y]), spans(b[y])
            if (
                len(xs) != 3
                or len(zs) != 4
                or max(np.diff(xs).max(), np.diff(zs).max()) > 1.6 * size
            ):
                continue
            match = abs(upper.mean(1)[:, None] - xs.mean(1)).argmin(1)
            if (
                len(set(match)) < 2
                or abs(xs[match] - upper).max() > size
                or abs(zs[:2] - upper_z).max() > size
            ):
                continue
            slope = np.diff(zs[order].mean(1))[0] / np.ptp(xs[match].mean(1))
            expected = xs[match].mean() - (zs[2:].mean() - zs[:2].mean()) * slope
            if abs(xs[[0, 2]].mean() - expected) > size:
                continue
            lower = xs[match]
            # Give both outer feet an ordered slot even when one is
            # superposed. At lower rows it may separate again.
            xs = np.vstack((xs[0], lower, xs[-1]))
            match = np.array([1, 2])
            break
    if lower is None and tilted:
        # Complementary case: the middle two depths stay superposed.
        # Hand the common span to both legs only when the independent
        # front spans and the known rear depth support that pairing.
        for y in range(end, min(n, end + int(0.28 * width))):
            xs, zs = spans(a[y]), spans(b[y])
            if (
                len(xs) != 4
                or len(zs) != 3
                or max(np.diff(xs).max(), np.diff(zs).max()) > 1.6 * size
            ):
                continue
            match = abs(upper.mean(1)[:, None] - xs.mean(1)).argmin(1)
            if (
                len(set(match)) < 2
                or abs(xs[match] - upper).max() > size
                or abs(zs[:2] - upper_z).max() > size
            ):
                continue
            lower = xs[match]
            zs = zs[[0, 1, 1, 2]]
            break
    if lower is None:
        return
    bottom = y
    if np.diff(lower).min() < 3 or np.diff(upper).min() < 3:
        return
    assignment = np.zeros(4, int)
    assignment[match] = order
    rest = np.setdiff1d(np.arange(4), match)
    assignment[rest] = np.array(order) + len(upper_z)
    if tilted:
        front_vec = np.array([np.ptp(xs[rest].mean(1)), np.ptp(zs[2:].mean(1))])
        rear_vec = np.array([np.ptp(xs[match].mean(1)), np.ptp(zs[:2].mean(1))])
        if abs(np.arctan2(*front_vec[::-1]) - np.arctan2(*rear_vec[::-1])) > 0.09:
            return

    paths = {}
    for row in range(first, end):
        f = (row - first + 1) / (bottom - first + 1)
        rails = np.rint(upper * (1 - f) + lower * f).astype(int)
        depth = spans(b[row])[0]
        if tilted and np.ptp(depth) > size * 1.6:
            depth = np.rint(upper_z[0] * (1 - f) + zs[0] * f).astype(int)
        paths[row] = (rails, depth)

    # The rear image must show two posts against the material of the
    # broad foreground part. A bridging rail would fill that interval.
    def pigment(rgb):
        rgb = np.median(rgb.astype(float), 0)
        return rgb / max(1, rgb.sum())

    # At the lower join the two silhouettes may touch in one camera
    # one sample before the other. Leave this transition row intact.
    last = end - 1
    spans_last = spans(b[last])
    if not tilted and len(spans_last) == 2 and spans_last[1, 0] - spans_last[0, 1] == 1:
        rails = paths[last][0]
        left, right = rails[0, 1], rails[1, 0]
        if right - left >= 8:
            rear = back.rgb[last, ::-1]
            center = pigment(rear[left + 2 : right - 2])
            if np.linalg.norm(
                center - pigment(front.rgb[last, left + 2 : right - 2])
            ) < 0.06 and all(
                np.linalg.norm(center - pigment(rear[i + 1 : j - 1])) < 0.06
                for i, j in rails
            ):
                paths.pop(last)
    visible = 0
    for row, (rails, depth) in paths.items():
        rear = back.rgb[row, ::-1]
        r, h = rails[0, 1], rails[1, 0]
        if h - r < 8 or not a[row, r + 2 : h - 2].all():
            continue
        colors = [pigment(rear[i + 1 : j - 1]) for i, j in rails]
        middle = pigment(rear[r + 2 : h - 2])
        if tilted and max(np.linalg.norm(c - middle) for c in colors) > 0.15:
            # One support can be partly masked by a foreground strut.
            if min(np.linalg.norm(c - middle) for c in colors) < 0.10:
                continue
        if min(np.linalg.norm(c - middle) for c in colors) < 0.10:
            return
        if np.linalg.norm(middle - pigment(front.rgb[row, r + 2 : h - 2])) < 0.08:
            visible += 1
    if visible < 0.45 * len(paths):
        return
    # Continue both tilted posts across the overlapping depth layer.
    far = zs[: len(upper_z)]
    extended = {
        row: np.rint(
            upper_z + (far - upper_z) * (row - first + 1) / (bottom - first + 1)
        ).astype(int)
        for row in paths
    }
    return paths, bottom, assignment, order, extended, xs, zs


def align(base, current):
    if len(base) == len(current):
        return np.arange(len(base))
    if len(base) != 4 or len(current) != 3:
        return
    nearest = abs(base.mean(1)[:, None] - current.mean(1)).argmin(1)
    if (
        len(set(nearest)) != 3
        or abs(current[nearest].mean(1) - base.mean(1)).max()
        > np.diff(base).max() * 1.5
    ):
        return
    return nearest


def profile_edge(vs, cut, width, order):
    # The pairing fixes the slope sign even when both orientations
    # have similar contrast. Require pointwise support across the span.
    from scipy import ndimage as nd

    x, z = [spans(v.mask[cut + 2]).mean(1) for v in vs[:2]]
    slope = np.diff(z[order])[0] / np.ptp(x)
    line = (np.arange(len(vs[0].mask)) - x.mean()) * slope + z.mean()
    cols = np.arange(round(x[0]), round(x[1]))
    gray = vs[-1].rgb.max(2).astype(float)
    gz, gx = np.gradient(nd.gaussian_filter(gray, 0.75))
    g = (gz - slope * gx) / np.hypot(1, slope)
    g *= 160 / np.maximum(gray, 65)
    offsets = np.arange(round(0.07 * width), round(0.36 * width))
    probe = np.rint(line[cols]).astype(int) + offsets[:, None]
    vals = abs(g[probe.clip(0, len(line) - 1), cols])
    good = nd.maximum_filter1d(vals, 5, axis=0) > 10
    scores = good.mean(1)
    best = np.argmax(scores)
    # A nearly diagonal edge can have weak lighting contrast. Require
    # independent corroboration by the opposite rim in that case.
    rear = vs[-1].mask.argmax(0)[cols] - line[cols]
    parallel = (
        np.ptp(line[cols]) > 0.24 * width
        and np.quantile(rear, 0.9) < 0
        and np.ptp(rear) < 0.11 * width
    )
    if scores[best] > 0.57 or (
        parallel and scores[best] > 0.19 and 0.11 * width < offsets[best] < 0.31 * width
    ):
        return line + offsets[best]


def carve(field, views, report):
    from .rim_depth import CYCLE, frames, inclined
    from .volume import signed

    for name, vs, start, cut, width in frames(views, max_ratio=0.95):
        result = trace(vs, cut, width)
        if result is None:
            continue
        paths, bottom, assignment, order, extended, base, base_z = result
        n = len(field)
        layers = np.rot90(field, -CYCLE.index(name), axes=(0, 2))[:, ::-1, :]
        changes = {}
        planes = {}
        if order[0] != order[1]:
            line = inclined(vs, cut, width)
            if line is None:
                line = profile_edge(vs, cut, width, order)
            if line is not None:
                from scipy import ndimage as nd

                top = vs[-1]
                edge = nd.gaussian_filter(
                    top.rgb.max(2).astype(float), 0.85, order=(1, 0)
                )
                probe = np.arange(-int(0.06 * width), int(0.06 * width) + 1)[
                    :, None
                ] + np.rint(line).astype(int)
                probe = probe.clip(0, n - 1)
                cols = np.arange(n)
                gradient = abs(edge[probe, cols])
                best = gradient.argmax(0)
                target = nd.gaussian_filter1d(
                    np.where(gradient[best, cols] > 15, probe[best, cols], line),
                    max(2, width * 0.035),
                )
                for row in range(start, cut):
                    occupied = layers[:, row] > 0
                    if not occupied.any():
                        continue
                    # The side silhouette constrains the furthest visible
                    # depth on every row. Keep at least one ray at that depth.
                    last = np.where(occupied)[1].max()
                    offset = max(0.5, last - target[occupied[:, last]].max())
                    keep = cols[None, :] <= target[:, None] + offset
                    if all(
                        np.array_equal(occupied.any(k), (occupied & keep).any(k))
                        for k in (0, 1)
                    ):
                        changes[row] = keep
                        planes[row] = target + offset
            for y in range(cut, min(paths)):
                xs, zs = spans(vs[0].mask[y]), spans(vs[1].mask[y])
                if len(xs) != 2 or len(zs) != 2:
                    if y == cut:
                        continue
                    return
                keep = np.ones((n, n), bool)
                for i, (left, right) in enumerate(xs):
                    near, far = zs[1 - order[i]]
                    keep[left:right, near:far] = False
                changes[y] = keep
        for y, (rails, depth) in paths.items():
            allowed = np.zeros(n, bool)
            for i, (left, right) in enumerate(rails):
                if order[i] == 0:
                    allowed[left:right] = True
            keep = np.ones((n, n), bool)
            keep[~allowed, : depth[1]] = False
            if order[0] != order[1]:
                profile = extended[y][order]
                x0, x1 = rails.mean(1)
                z0, z1 = profile[:, 1]
                edge = z0 + (np.arange(n) - x0) * (z1 - z0) / (x1 - x0)
                clip = np.arange(n)[None, :] < np.maximum(depth[1], edge[:, None])
                for (left, right), (near, far) in zip(rails, profile):
                    clip[left:right, near - 1 : far + 1] = False
                keep = ~clip
                # Keep the gap between the first support and the panel
                # open when their depth intervals temporarily merge.
                left, right = rails[order.index(0)]
                far = profile[order.index(0), 1]
                keep[
                    max(0, left - 1) : right + 1,
                    far : far + max(2, round(0.016 * n)),
                ] = False
            changes[y] = keep
        # When two feet overlap in front, their side spans can still
        # separate them. Track the merged pair back to the first split.
        for y in range(max(paths) + 1, n):
            xs, zs = spans(vs[0].mask[y]), spans(vs[1].mask[y])
            if y < bottom and len(xs) == len(base) and len(zs) == len(base_z):
                continue
            if y < bottom and (
                np.diff(zs).max(initial=0) > 2.5 * np.diff(base_z).max()
                or np.diff(xs).max(initial=0) > 2.5 * np.diff(base).max()
            ):
                continue
            along = align(base, xs)
            across = align(base_z, zs)
            if along is None or across is None:
                continue
            keep = np.ones((n, n), bool)
            for i, (left, right) in enumerate(xs):
                for j, (z1, z2) in enumerate(zs):
                    if j not in across[assignment[along == i]]:
                        keep[left:right, z1:z2] = False
            changes[y] = keep
        # Check all observed rays before committing the cut. In particular
        # do not remove a foot that is independently visible from above.
        remaining = (layers > 0).sum(1)
        for y, keep in changes.items():
            occupied = layers[:, y] > 0
            reduced = occupied & keep
            if any(not np.array_equal(occupied.any(k), reduced.any(k)) for k in (0, 1)):
                return
            remaining -= occupied & ~keep
        if np.any((remaining == 0) & (layers > 0).any(1)):
            return
        for y, keep in changes.items():
            distance = (
                planes[y][:, None] - np.arange(n)[None, :] + 1e-6
                if y in planes
                else signed(keep)
            )
            np.minimum(layers[:, y], distance, out=layers[:, y])
        report.update(
            axis=name,
            first=min(paths),
            end=max(paths) + 1,
            bottom=bottom,
            rows=len(changes),
        )
        return
