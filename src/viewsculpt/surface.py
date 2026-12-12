"""Repair local folds using the pre-refinement vertex positions as anchors."""

import numpy as np
from scipy.sparse import coo_matrix


def conflicts(vertices, faces):
    try:
        from igl.predicates import find_self_intersections
    except ImportError as exc:
        raise ValueError(
            "Install viewsculpt[surface] to check triangle intersections"
        ) from exc
    # Match GLB POSITION precision before testing. Never pass collapsed faces
    # to the exact intersection predicates.
    a, b, c = vertices[faces.T]
    tiny = np.flatnonzero(np.linalg.norm(np.cross(b - a, c - a), axis=1) < 2e-12)
    if len(tiny):
        return tiny, dict(tiny=len(tiny), pairs=None)
    _, pairs, _ = find_self_intersections(vertices, faces)
    return np.unique(pairs), dict(tiny=0, pairs=len(pairs))


def guard(original, refined, faces):
    """Keep the same faces. Reduce displacement near intersections and re-test."""
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    start = np.asarray(original, dtype=float)
    motion = refined - start
    scale = np.ones(len(start))
    trace = []
    adj = None
    for step in range(13):
        positions = refined if step == 0 else start + motion * scale[:, None]
        v = np.ascontiguousarray(positions, dtype=np.float32).astype(float)
        if not np.isfinite(v).all():
            raise ValueError("Invalid surface vertices")
        bad, stats = conflicts(v, faces)
        trace.append(stats)
        if not len(bad):
            return v, dict(
                checks=trace,
                changed=int((scale < 1).sum()),
                fallback=bool((scale == 0).all()),
            )
        if step >= 11:
            scale[:] = 0
            continue
        if step >= 8:
            scale *= 0.5
            continue
        if adj is None:
            a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
            adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(v),) * 2).tocsr()
            adj = adj + adj.T
        region = np.zeros(len(v))
        region[faces[bad]] = 1
        for _ in range(2 + step // 2):
            region = np.maximum(region, np.where(adj @ region > 0, 0.5, 0))
        scale *= 1 - region * (0.65 if step < 4 else 1)
    raise ValueError("No intersection-free surface found, including the initial mesh")
