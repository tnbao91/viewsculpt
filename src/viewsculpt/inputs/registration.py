"""Integer registration of orthographic views with a shared physical scale."""

from collections import Counter
from itertools import product

import numpy as np

from .images import ROT, View

# Array coordinates are down, right. Each group is ordered along the
# same world axis (+X, -Y, +Z), including the optional bottom projection.
_AXES = {
    "x": (("front", 1, 1), ("back", 1, -1), ("top", 1, 1), ("bottom", 1, 1)),
    "y": tuple((name, 0, 1) for name in ("front", "back", "left", "right")),
    "z": (("left", 1, 1), ("right", 1, -1), ("top", 0, 1), ("bottom", 0, -1)),
}


def _translate(a, dy, dx):
    if a is None or (dy == 0 and dx == 0):
        return a
    h, w = a.shape[:2]
    out = np.zeros_like(a)
    y, x = max(dy, 0), max(dx, 0)
    out[y : h + min(dy, 0), x : w + min(dx, 0)] = a[y - dy : h - y, x - dx : w - x]
    return out


def _check(masks):
    front, left, top = masks["front"], masks["left"], masks["top"]
    pairs = {}
    for name, primary, opposite in [
        ("front", front, masks["back"][:, ::-1]),
        ("left", left, masks["right"][:, ::-1]),
        ("top", top, masks.get("bottom")),
    ]:
        if opposite is None:
            continue
        if name == "top":
            opposite = opposite[::-1]
        pairs[name] = float((primary & opposite).sum() / (primary | opposite).sum())
    # Each foreground ray needs a point supported by the other projections.
    # Products over the shared coordinate avoid allocating a cubic grid.
    xy = (front & masks["back"][:, ::-1]).astype("f")
    yz = (left & masks["right"][:, ::-1]).astype("f")
    zx = (top if "bottom" not in masks else top & masks["bottom"][::-1]).astype("f")
    possible = {"front": yz @ zx > 0, "left": xy @ zx.T > 0, "top": yz.T @ xy > 0}
    possible.update(
        back=possible["front"][:, ::-1],
        right=possible["left"][:, ::-1],
        bottom=possible["top"][::-1],
    )
    missing = {k: float((m & ~possible[k]).sum() / m.sum()) for k, m in masks.items()}
    return pairs, missing


def _frame(shifts, n):
    """A shared 3D translation has no observable effect on registration.
    Keep the largest consistent set of whole cameras fixed if at most two
    cameras account for the disagreement. Otherwise minimize total travel.
    """
    groups = [[row for row in group if row[0] in shifts] for group in _AXES.values()]
    anchors = [
        sorted({-sign * shifts[k][dim] for k, dim, sign in rows} | {0})
        for rows in groups
    ]
    best = None
    chosen = None
    for xyz in product(*anchors):
        candidate = {k: [0, 0] for k in shifts}
        for delta, group in zip(xyz, groups, strict=True):
            for k, dim, sign in group:
                candidate[k][dim] = shifts[k][dim] + sign * delta
        count = sum(any(pair) for pair in candidate.values())
        travel = [abs(x) for pair in candidate.values() for x in pair]
        key = (
            max(travel) > n // 8,
            min(count, 3),
            sum(travel),
            max(travel),
            sum(map(abs, xyz)),
            xyz,
        )
        if best is None or key < best:
            best = key
            chosen = candidate
    return chosen


def register_views(views):
    """Return translated View objects and a JSON report. Requires five square
    views at one resolution, optionally bottom. Shifts are [dy, dx] in pixels.
    A global translation is unobservable. Prefer a frame preserving all but
    two cameras, then minimum travel.
    Reject inconsistent inputs before predicting depth or writing a mesh.
    """
    views = list(views)
    names = {v.name for v in views}
    if (
        len(names) != len(views)
        or not set(ROT) - {"bottom"} <= names
        or names - set(ROT)
    ):
        raise ValueError(
            "Auto alignment requires front, back, left, right, top and optional bottom"
        )
    if any(v.mask is None or v.rgb is None or v.mask.ndim != 2 for v in views):
        raise ValueError("Invalid RGB or mask for registration")
    n = len(views[0].mask)
    masks = {}
    for v in views:
        for a, shape in (
            (v.rgb, (n, n, 3)),
            (v.mask, (n, n)),
            (v.normal, (n, n, 3)),
            (v.depth, (n, n)),
        ):
            if a is not None and (a.shape != shape or not np.isfinite(a).all()):
                raise ValueError(f"Invalid array for registration: {v.name}")
        m = v.mask.astype(bool, copy=False)
        if not m.any() or m[[0, -1]].any() or m[:, [0, -1]].any():
            raise ValueError(
                f"Auto alignment needs uncut foreground with a clear margin: {v.name}"
            )
        masks[v.name] = m
    shifts = {k: [0, 0] for k in masks}
    spread = {}
    ambiguous = []
    spans = {}
    for axis, group in _AXES.items():
        intervals = []
        for name, dim, sign in group:
            if name not in masks:
                continue
            idx = np.flatnonzero(masks[name].any(axis=1 - dim)[::sign])
            intervals.append((name, dim, sign, int(idx[0]), int(idx[-1])))
        widths = [hi - lo + 1 for _, _, _, lo, hi in intervals]
        spans[axis] = widths
        if max(widths) - min(widths) > max(1, round(n / 128)):
            raise ValueError(
                f"Inconsistent scale or silhouette on axis {axis}: spans {widths}"
            )
        twice = [lo + hi for _, _, _, lo, hi in intervals]
        # Snap the common center to an integer-pixel translation. Truncating
        # each shift independently can separate opposite masks by a pixel.
        counts = Counter(twice)
        middle = float(np.median(twice))
        # Prefer repeated centers when two cameras have moved. Choose a
        # common integer lattice even when the median is between pixels.
        target = min(
            counts, key=lambda t: (-counts[t], abs(t - middle), abs(t - (n - 1)), t)
        )
        spread[axis] = float(np.ptp(twice) / 2)
        for name, dim, sign, lo, hi in intervals:
            delta = sign * (target - lo - hi)
            shifts[name][dim] = int(delta / 2)
            if delta % 2:
                ambiguous.append((name, dim, 1 if delta > 0 else -1))
    if ambiguous:
        # Resolve odd raster widths with evidence from the other projections.
        # Reject underconstrained inputs rather than doing a large search.
        if len(ambiguous) > 4:
            raise ValueError("Too many half-pixel ambiguities in view bounds")

        def loss(candidate):
            moved = {k: _translate(m, *candidate[k]) for k, m in masks.items()}
            if any(m.sum() != masks[k].sum() for k, m in moved.items()):
                return np.inf
            overlap, unsupported = _check(moved)
            return sum(1 - v for v in overlap.values()) + sum(unsupported.values())

        options = []
        for flags in product((0, 1), repeat=len(ambiguous)):
            candidate = {k: v.copy() for k, v in shifts.items()}
            for (name, dim, direction), flag in zip(ambiguous, flags, strict=True):
                candidate[name][dim] += flag * direction
            options.append(candidate)
        shifts = min(options, key=loss)
    shifts = _frame(shifts, n)
    moved = []
    for v in views:
        dy, dx = shifts[v.name]
        if max(abs(dy), abs(dx)) > n // 8:
            raise ValueError(f"Excessive translation for {v.name}: {[dy, dx]}")
        mask = _translate(masks[v.name], dy, dx)
        if (
            mask.sum() != masks[v.name].sum()
            or mask[[0, -1]].any()
            or mask[:, [0, -1]].any()
        ):
            raise ValueError(f"Translation would clip {v.name}")
        moved.append(
            View(
                v.name,
                _translate(v.rgb, dy, dx),
                mask,
                _translate(v.normal, dy, dx),
                _translate(v.depth, dy, dx),
            )
        )
    pairs, missing = _check({v.name: v.mask for v in moved})
    if min(pairs.values()) < 0.98:
        raise ValueError(f"Opposite silhouettes disagree after registration: {pairs}")
    if any(
        rate * masks[k].sum() > max(4, 0.0015 * masks[k].sum())
        for k, rate in missing.items()
    ):
        raise ValueError(
            f"Inconsistent orthographic projections after registration: {missing}"
        )
    return moved, dict(
        applied=any(any(v) for v in shifts.values()),
        shifts_yx=shifts,
        initial_spread=spread,
        fixed_views=sorted(k for k, pair in shifts.items() if not any(pair)),
        axis_spans=spans,
        half_pixel_choices=len(ambiguous),
        pair_iou=pairs,
        unsupported=missing,
    )
