"""Use the visible seam between overlapping round supports to infer depth order."""

import numpy as np

from ..fusion.tracks import runs


def split(views, start, end):
    votes = []
    diameters = []
    for view in views:
        if view.name == "top":
            continue
        mask = view.mask[::-1]
        image = view.rgb[::-1].astype(float).mean(2)
        middle = (start + end) // 2
        intervals = runs(mask[middle])
        if len(intervals) != 2:
            raise ValueError("Inconsistent paired supports")
        offsets = []
        for lo, hi in intervals:
            w = hi - lo
            if w < 12:
                raise ValueError("Insufficient seam resolution")
            patch = image[middle:end, lo:hi]
            edge = np.abs(np.diff(patch, axis=1))
            margin = round(0.21 * w)
            peak = np.argmax(edge[:, margin:-margin], axis=1) + margin
            strength = edge[np.arange(len(edge)), peak]
            valid = strength > np.maximum(10, np.ptp(patch, axis=1) * 0.28)
            if valid.sum() < len(edge) * 0.4:
                raise ValueError("Weak interior seam")
            raw = peak + 1 - w / 2
            delta = float(np.median(raw[valid]))
            if np.median(abs(raw[valid] - delta)) > 0.8:
                raise ValueError("Unstable seam")
            # The fillet widens the nearer cylinder at the top of its shaft.
            if abs(delta) < 0.5:
                head = valid & (
                    np.arange(len(valid)) >= len(valid) - max(4, round(w * 0.17))
                )
                shifts = raw[head]
                shifts = shifts[abs(shifts) > 0.4]
                if len(shifts) and abs(np.median(shifts)) <= w * 0.12:
                    delta = float(np.median(shifts))
            offsets.append(delta)
            diameters.append(w / 2 + abs(np.median(raw[valid])))
        votes.append(np.mean(offsets))
    if len(votes) != 4 or max(diameters) - min(diameters) > 2:
        raise ValueError("Unequal profiles")
    if max(votes) < 0 or min(votes) > 0:
        return float(np.median(diameters)), np.sign(votes[0]), votes
    raise ValueError("Ambiguous seam orientation")


def pair(x, z, sign):
    """The visible cylinder ends at the seam. Enforce ordering in both projections."""
    from itertools import permutations

    def loss(p):
        j = np.array(p)
        y = z[j]
        # Front sees +Z, left sees -X. The opposite cameras reverse screen order.
        if np.any(sign * (y[::2] - y[1::2]) <= 0):
            return np.inf
        q = x[np.argsort(j)]
        if np.any(sign * (q[1::2] - q[::2]) <= 0):
            return np.inf
        xy = np.column_stack((x - x.mean(), y - y.mean()))
        distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        return np.std(np.linalg.norm(xy, axis=1)) - distances.min()

    p = min(permutations(range(4)), key=loss)
    if not np.isfinite(loss(p)):
        raise ValueError("No consistent seam order")
    return np.array(p)
