"""Find hanging branches by sweeping a horizontal plane up a closed surface."""

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

from ..mesh import Mesh


@njit(cache=True)
def sweep(order, height, indptr, indices):
    parent = np.arange(len(order))
    count = np.zeros(len(order), np.int64)
    events = []
    for i in order:
        count[i] = 1
        for k in indices[indptr[i] : indptr[i + 1]]:
            if not count[k]:
                continue
            a, b = i, k
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a == b:
                continue
            if height[a] < height[b]:
                a, b = b, a
            if count[a] >= 32:
                events.append((a, i, count[a], count[b]))
            parent[a] = b
            count[b] += count[a]
    return events


def candidates(m, n):
    v = m.vertices * n / 2
    f = m.faces
    y = v[:, 1]
    graph = csr_matrix(
        (np.ones(f.size, dtype="b"), (f.ravel(), np.roll(f, 1, axis=1).ravel())),
        shape=(len(v),) * 2,
    )
    events = sweep(np.argsort(y), y, graph.indptr, graph.indices)
    # A short, low-persistence ripple is not a support. Count the global
    # minimum separately because its component survives every merge.
    tips = [y.min()] + [y[a] for a, b, _, _ in events if y[b] - y[a] >= 0.06 * n]
    for seed, end, count, _ in events:
        if sum(t < y[seed] - 0.015 * n for t in tips) < 4:
            continue
        if (
            y[seed] - y.min() < 0.07 * n
            or y[end] - y[seed] < 0.06 * n
            or count > len(y) * 0.28
        ):
            continue
        hit = np.zeros(len(y), bool)
        hit[seed] = True
        stack = [seed]
        while stack:
            i = stack.pop()
            for k in graph.indices[graph.indptr[i] : graph.indptr[i + 1]]:
                if not hit[k] and y[k] < y[end]:
                    hit[k] = True
                    stack.append(k)
        if np.ptp(v[hit], axis=0)[[0, 2]].max() > 0.6 * n:
            continue
        # Preserve broad foot contacts even if the four profiles overlap.
        tip = v[hit & (y < y[seed] + n * 0.006)]
        if np.ptp(tip, axis=0)[[0, 2]].min() > 0.035 * n:
            continue
        yield hit, y[end], v[seed]


def compress(m, n, hit, h, scale=0.09):
    v = m.vertices.copy()
    v[hit, 1] = h * 2 / n * (1 - scale) + v[hit, 1] * scale
    return Mesh(v.astype("f").astype(float), m.faces)


def trim(m, views):
    """Only retract dangling tips that have almost no unique silhouette."""
    from ..mesh.surface import conflicts
    from .contour import errors, project

    n = len(views[0].mask)
    report = dict(tested=0, proposals=[], accepted=False)
    obj = m
    before = None
    for hit, h, seed in candidates(m, n):
        report["tested"] += 1
        if before is None:
            before = errors(m, views)
        trial = compress(obj, n, hit, h)
        change = [int((a ^ b).sum()) for a, b in zip(before, errors(trial, views))]
        if max(change) > 0.08 * n or sum(change) > 0.3 * n:
            continue
        report["proposals"].append(
            dict(vertices=int(hit.sum()), height=float(h - seed[1]), changed=change)
        )
        obj = trial
    if obj is m:
        return m, report
    if len(conflicts(obj.vertices, obj.faces)[0]):
        report["reason"] = "intersections"
        return m, report
    trial = project(obj, views, steps=4, passes=6)
    old = [int(x.sum()) for x in before]
    new = [int(x.sum()) for x in errors(trial, views)]
    report.update(before=old, after=new)
    if any(b > a for a, b in zip(old, new)):
        report["reason"] = "silhouette"
        return m, report
    report["accepted"] = True
    return trial, report
