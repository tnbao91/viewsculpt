"""Estimate local reflection and preserve asymmetric projections in the side view."""

import numpy as np
from lod_repair import fix
from scipy import ndimage as nd
from scipy.sparse import coo_matrix

from viewsculpt import Mesh


def spans(a):
    return np.flatnonzero(np.diff(np.r_[False, a, False])).reshape(-1, 2)


def detect(views):
    maps = {v.name: v.mask for v in views}
    if "front" not in maps or "left" not in maps:
        return None
    front, side = maps["front"], maps["left"]
    n = len(front)
    edges = np.array([[np.argmax(r), n - 1 - np.argmax(r[::-1])] for r in front])
    large = front.sum(1) > 0.24 * n
    if large.sum() < n * 0.23:
        return None
    centers = edges.mean(1)
    mid = np.median(centers[large])
    stable = large & (abs(centers - mid) < n * 0.014)
    if stable.sum() < large.sum() * 0.5:
        return None
    mid = np.median(centers[stable])
    idx = np.arange(n)
    reflected = 2 * mid - idx
    reflected = np.rint(reflected).astype(int)
    overlap = (
        front & front[:, reflected.clip(0, n - 1)] & (reflected >= 0) & (reflected < n)
    ).sum() / front.sum()
    if overlap < 0.82:
        return None
    labels, count = nd.label(large & (abs(centers - mid) > n * 0.02))
    for label in sorted(range(1, count + 1), key=lambda k: -(labels == k).sum()):
        rows = np.where(labels == label)[0]
        if len(rows) < n * 0.065:
            continue
        direction = np.sign(np.median(centers[rows] - mid))
        split = []
        for j in rows:
            frontparts = spans(front[j])
            sideparts = spans(side[j])
            if len(frontparts) != 2 or len(sideparts) != 2:
                continue
            major = int(np.argmax(np.diff(frontparts).ravel()))
            if (1 - 2 * major) != direction:
                continue
            if abs(frontparts[major].mean() - 0.5 - mid) > n * 0.025:
                continue
            rear = int(np.argmax(np.diff(sideparts).ravel()))
            cut = sideparts[:, 1][0] * 0.5 + sideparts[:, 0][1] * 0.5 - 0.5
            split.append([j, cut, 1 if rear == 1 else -1])
        if len(split) < 4:
            continue
        zsign = np.median(np.array(split)[:, 2])
        if abs(zsign) != 1:
            continue
        return dict(
            axis=float(mid),
            sign=int(direction),
            lo=int(rows[0]),
            hi=int(rows[-1]),
            split=len(split),
            cut=float(np.median(np.array(split)[:, 1])),
            zsign=int(zsign),
            symmetry=float(overlap),
        )
    return None


def ramp(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def mirror(obj, info, n=192, sigma=1.5, extension=0.15, strength=1.0, trim=False):
    v = obj.vertices * n / 2
    x, y, z = v.T
    mid = (n - 1) / 2
    sign = info["sign"]
    center = info["axis"] - mid
    # Project both halves onto one side image indexed by height and world Z.
    left = obj.render("left", n)[0] + center
    right = obj.render("right", n)[0][:, ::-1] - center
    target, source = (left, right) if sign == 1 else (right, left)
    valid = (target > 0) & (source > 0) & np.isfinite(target) & np.isfinite(source)
    u = np.arange(n)[None, :]
    delta = (u - info["cut"]) * info["zsign"]
    weight = ramp((delta - 1) / 10) * valid
    width = np.maximum(1, np.where(valid, source, 0))
    gap = np.where(valid, target, 0) - width
    gap = np.minimum(0, gap) if trim else gap
    gap = np.clip(gap, -0.48 * width, 0.3 * width)

    def sample(a):
        return nd.map_coordinates(
            nd.gaussian_filter(a, sigma), [mid - y, mid + z], order=1
        )

    change = sample(gap * weight) / np.maximum(sample(weight), 0.15)
    w = ramp((mid - y - info["lo"] + n * extension) / (0.07 * n)) * ramp(
        (info["hi"] + n * 0.06 - mid + y) / (0.055 * n)
    )
    w *= ramp((sign * (x - center)) / 18) * ramp(
        ((mid + z - info["cut"]) * info["zsign"] - 1) / 9
    )
    w *= ramp((sign * (x - center) + 8) / np.maximum(4, sample(width)))
    f = obj.faces
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    deg = np.maximum(1, A.sum(1).A1)
    d = w * change * strength
    for _ in range(3):
        d = d * 0.6 + 0.4 * (A @ d) / deg
    v[:, 0] += sign * d
    return fix(Mesh(v * 2 / n, f))[0]
