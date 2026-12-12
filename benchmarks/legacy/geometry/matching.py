"""Resolve the footprints of upright rectangular parts on a uniform plinth."""

from itertools import permutations

import numpy as np
from scipy import ndimage as nd

from ..fusion.multiview import topology
from ..mesh import Mesh
from ..mesh.surface import conflicts
from .contour import errors
from .sections import inset, solid, spans


def chroma(pixels):
    values = pixels.astype(float)
    return values / np.maximum(values.sum(-1, keepdims=True), 1)


def bands(view):
    mask = view.mask
    occupied = spans(mask.any(1))
    if len(occupied) != 1:
        raise ValueError("Disconnected support")
    start, end = occupied[0]
    bottom = spans(mask[end - 1])
    if len(bottom) != 1:
        raise ValueError("Split base")
    changed = np.flatnonzero(np.any(mask[:end] != mask[end - 1], axis=1))
    if not len(changed):
        raise ValueError("Missing base")
    split = changed[-1] + 1
    if split - start < 6 or end - split < 4:
        raise ValueError("Missing distinct base")
    a, b = bottom[0]
    runs = []
    # Two uprights may touch in one projection. Split a connected run
    # wherever its upper silhouette changes, then verify each whole column.
    heights = mask[:split].argmax(0)
    for left, right in spans(mask[split - 1]):
        if left <= a or right >= b:
            raise ValueError("Unbounded support")
        cuts = np.r_[
            left, np.flatnonzero(np.diff(heights[left:right])) + left + 1, right
        ]
        for lo, hi in zip(cuts, cuts[1:]):
            top = heights[lo]
            if hi - lo < 3 or split - top < 5 or not mask[top:split, lo:hi].all():
                raise ValueError("Variable width")
            runs.append(tuple(map(int, (lo, hi, top))))
    return tuple(map(int, (split, end, a, b))), runs


def checked_mesh(boxes, size):
    layers = [("block", *b) for b in boxes]
    v, f = inset(solid(layers, size, 0))
    v = (v * 2 / size).astype("f").astype(float)
    if topology(v, f) != (1, 0) or len(conflicts(v, f)[0]):
        raise ValueError("Invalid matched geometry")
    return Mesh(v, f)


def footprints(views):
    vs = {q.name: q for q in views}
    top = vs["top"]
    n = len(top.mask)
    (split, end, x0, x1), X = bands(vs["front"])
    (other, low, z0, z1), Z = bands(vs["left"])
    if (
        (split, end) != (other, low)
        or max(len(X), len(Z)) > 12
        or max(len(X), len(Z)) < 2
    ):
        raise ValueError("No separate parts")
    if not top.mask[z0:z1, x0:x1].all() or int(top.mask.sum()) != (x1 - x0) * (z1 - z0):
        raise ValueError("Inconsistent base")
    for name, opposite, runs in [("front", "back", X), ("left", "right", Z)]:
        mask = vs[name].mask
        if not np.array_equal(mask, vs[opposite].mask[:, ::-1]):
            raise ValueError("Conflicting contours")
        expected = np.zeros_like(mask[:split])
        for lo, hi, row in runs:
            expected[row:, lo:hi] = True
        if not np.array_equal(mask[:split], expected):
            raise ValueError("Extra geometry")
    base = [split, end, x0, x1, z0, z1]
    rgb = top.rgb.astype(float)
    rim = top.mask & ~nd.binary_erosion(top.mask)
    ground = np.median(rgb[rim], 0)
    marked = top.mask & (np.max(abs(rgb - ground), axis=-1) > 12)
    labels, num = nd.label(marked)
    if num > 24:
        raise ValueError("Noisy top")
    if num:
        if np.max(abs(rgb[top.mask & ~marked] - ground)) > 10:
            raise ValueError("Base variation")
        boxes = [base]
        tones = []
        for i, (rows, cols) in enumerate(nd.find_objects(labels), start=1):
            a, b = cols.start, cols.stop
            c, d = rows.start, rows.stop
            if min(b - a, d - c) < 3 or not (labels[rows, cols] == i).all():
                raise ValueError("Irregular footprint")
            hits = [h for lo, hi, h in X if (a, b) == (lo, hi)] + [
                h for lo, hi, h in Z if (c, d) == (lo, hi)
            ]
            if not hits or min(a - x0, x1 - b, c - z0, z1 - d) <= 0:
                raise ValueError("Unconfirmed footprint")
            boxes.append([max(hits), split, a, b, c, d])
            region = rgb[rows, cols]
            tone = np.median(region.reshape(-1, 3), 0)
            if (
                np.max(abs(region - tone)) > 10
                or np.linalg.norm(chroma(tone) - chroma(ground)) < 0.07
            ):
                raise ValueError("Weak pigment evidence")
            tones.append(chroma(tone))
        if len(boxes) < 3:
            raise ValueError("Too few footprints")
        # A shorter part can share both projected spans with taller neighbors.
        # Its first visible row still fixes its height if its color is unique
        # along that projection. Recheck every pixel after assigning heights.
        for index, tone in enumerate(tones):
            box = boxes[index + 1]
            heights = []
            for axis, names in [(2, ("front", "back")), (4, ("left", "right"))]:
                lo, hi = box[axis : axis + 2]
                if any(
                    j != index
                    and other[axis] < hi
                    and other[axis + 1] > lo
                    and np.linalg.norm(tones[j] - tone) < 0.09
                    for j, other in enumerate(boxes[1:])
                ):
                    continue
                for name in names:
                    q = vs[name]
                    sl = (
                        slice(lo, hi)
                        if name in ("front", "left")
                        else slice(n - hi, n - lo)
                    )
                    hits = q.mask[:split, sl] & (
                        np.linalg.norm(chroma(q.rgb[:split, sl]) - tone, axis=2) < 0.045
                    )
                    visible = np.flatnonzero(hits.sum(1) >= (hi - lo) * 0.75)
                    if len(visible):
                        heights.append(int(visible[0]))
            if heights:
                box[0] = max(box[0], min(heights))
        # Test the visible color of each predicted part, including partial overlaps.
        evidence = np.zeros(len(tones), int)
        for name, axis, near, reverse in [
            ("front", 2, 5, False),
            ("back", 2, 4, True),
            ("left", 4, 2, False),
            ("right", 4, 3, True),
        ]:
            q = vs[name]
            labels = np.zeros((split, n), int)
            order = sorted(
                range(1, len(boxes)),
                key=lambda i: boxes[i][near],
                reverse=near in (2, 4),
            )
            for i in order:
                start, stop = boxes[i][axis : axis + 2]
                labels[boxes[i][0] :, start:stop] = i
            if reverse:
                labels = labels[:, ::-1]
            if not np.array_equal(labels > 0, q.mask[:split]):
                raise ValueError("Inconsistent projection")
            for i, tone in enumerate(tones, 1):
                pixels = q.rgb[:split][labels == i]
                if len(pixels):
                    if np.max(abs(pixels.astype(float) - np.median(pixels, 0))) > 10:
                        raise ValueError("Surface detail")
                    if np.max(np.linalg.norm(chroma(pixels) - tone, axis=1)) > 0.045:
                        raise ValueError("Conflicting pigment")
                    evidence[i - 1] += 1
            pixels = q.rgb[split:][q.mask[split:]].astype(float)
            if np.max(abs(pixels - np.median(pixels, 0))) > 10:
                raise ValueError("Detail on support")
        if not evidence.all():
            raise ValueError("Hidden part")
        return [boxes], "pigment"
    if not 2 <= len(X) == len(Z) <= 5:
        raise ValueError("Insufficient assignment cues")
    # Without color, touching runs in both projections can describe
    # stepped solids or blocks that only meet along a non-manifold edge.
    if all(any(a[1] == b[0] for a, b in zip(runs, runs[1:])) for runs in (X, Z)):
        raise ValueError("Touching runs in both projections")
    for q in views:
        pixels = q.rgb[q.mask].astype(float)
        if np.max(abs(pixels - np.median(pixels, 0))) > 4:
            raise ValueError("Unresolved color")
    choices = []
    for perm in permutations(Z):
        if all(x[2] == z[2] for x, z in zip(X, perm)):
            choices.append(
                [base]
                + [[h, split, a, b, c, d] for (a, b, h), (c, d, _) in zip(X, perm)]
            )
    if not choices:
        raise ValueError("Unmatched heights")
    return choices, "one_to_one_height"


def resolve(m, views):
    n = len(views[0].mask)
    choices, method = footprints(views)
    if len(choices) > 1:
        return m, dict(
            selected=False,
            reason="Multiple one-to-one assignments",
            method=method,
            count=len(choices),
            alternatives=choices,
        )
    trial = checked_mesh(choices[0], n)
    if any(mask.any() for mask in errors(trial, views)):
        raise ValueError("Contours disagree")
    if topology(m.vertices, m.faces) != (1, 0):
        raise ValueError("Preserve existing topology")
    return trial, dict(
        selected=True,
        method=method,
        boxes=choices[0],
        assumption=(
            "One upright per run in each lateral projection"
            if method == "one_to_one_height"
            else "Each rectangular pigment patch defines a footprint; indistinguishable heights use the silhouette envelope"
        ),
        mask_errors=[0] * len(views),
        before=[int(mask.sum()) for mask in errors(m, views)],
    )


def material_colors(vertices, views, boxes):
    """Use a common top palette only if the supplied lighting is consistent."""
    top = next(q for q in views if q.name == "top")
    n = len(top.mask)
    base = np.median(top.rgb[top.mask & ~nd.binary_erosion(top.mask)], 0)
    colors = np.broadcast_to(base, (len(vertices), 3)).copy()
    pixels = vertices * [1, -1, 1] + n / 2
    for start, end, a, b, c, d in boxes[1:]:
        tone = np.median(top.rgb[c:d, a:b].reshape(-1, 3), 0)
        inside = np.all(
            (pixels >= [a - 0.0001, start - 0.0001, c - 0.0001])
            & (pixels <= [b + 0.0001, end - 0.0001, d + 0.0001]),
            1,
        )
        colors[inside] = tone
    palette = np.unique(colors, axis=0)
    for q in views:
        rgb = q.rgb[q.mask].astype(float)
        if np.any(
            np.minimum.reduce([np.max(abs(rgb - t), axis=1) for t in palette]) > 10
        ):
            return None
    return np.round(colors).astype("uint8")
