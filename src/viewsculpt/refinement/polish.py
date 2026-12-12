"""Denoise high-frequency surface relief using edge-aware normal diffusion."""

import numpy as np
from scipy.sparse import coo_matrix, diags

from ..geometry.contour import lock
from ..geometry.grip import preserve
from ..inputs.images import unit
from ..mesh import Mesh, normals
from ..mesh.surface import guard
from .detail import diffuse, diffusion


def filtered(m, vs, scale=0.32, steps=20):
    n = len(vs[0].mask)
    f = m.faces
    start = m.vertices * (n / 2)
    g = normals(start, f)
    smooth = diffusion(start, f)
    guide = unit(diffuse(smooth, g, 3))
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    edge = start[j] - start[i]
    dist = np.linalg.norm(edge, axis=1)
    error = ((guide[i] - guide[j]) ** 2).sum(1)
    w = np.exp(-0.5 * error / scale**2) / np.maximum(0.3, dist)
    a = coo_matrix((w, (i, j)), shape=smooth.shape).tocsr()
    a = diags(1 / np.maximum(1.0e-7, a.sum(1).A1)) @ a
    target = unit(diffuse(a, g, steps))
    # Adjacent tangent planes should agree at the midpoint of each edge.
    mid = unit(target[i] + target[j])
    shift = np.einsum("ij,ij->i", edge, mid)
    rhs = np.bincount(i, weights=w * shift, minlength=len(g)) / np.maximum(
        np.bincount(i, weights=w, minlength=len(g)), 1e-7
    )
    v = np.zeros(len(g))
    for _ in range(steps * 2):
        v = 0.95 * (a @ v + rhs)
    trial = start + target * np.clip(v, -1.4, 1.4)[:, None]
    trial = preserve(start, trial, f, np.ones(len(start), bool))
    b = lock(m, Mesh(trial * 2 / n, f), vs, passes=5)
    x, _ = guard(m.vertices, b.vertices, f)
    return Mesh(x, f)


def evidence(views):
    from scipy.ndimage import binary_erosion

    from .detail import texture_fraction

    # A diffuse surface with a single base color changes brightness while
    # retaining its RGB ratios. Exclude near black and background edges.
    spread = []
    for v in views:
        rgb = v.rgb[binary_erosion(v.mask, iterations=2)].astype(float)
        rgb = rgb[rgb.mean(1) > 15]
        if len(rgb) < 100:
            continue
        chrom = rgb / rgb.mean(1, keepdims=True)
        spread.append(
            float(
                np.linalg.norm(
                    np.percentile(chrom, 90, axis=0) - np.percentile(chrom, 10, axis=0)
                )
            )
        )
    return float(np.median(spread)) if len(spread) >= 3 else 0.0, texture_fraction(
        views
    )


def settings(views):
    from ..geometry.revolution import profile

    if profile(views) is not None:
        return
    spread, contrast = evidence(views)
    dark = float(np.median([np.mean(v.rgb[v.mask].mean(1) < 20) for v in views]))
    if contrast < 0.04 or (spread < 0.15 and not (dark > 0.30 and contrast > 0.22)):
        return
    return dict(
        chroma=spread,
        contrast=contrast,
        dark=dark,
        detail=0.0 if contrast > 0.20 else 1.0,
    )


def finish(result, views, n, info):
    from ..geometry.contour import errors

    v, f, history, extra = result
    report = extra["multiview"]
    report["material"] = info
    if report["selected"] not in ("standard", "joint"):
        return result
    try:
        m = Mesh((v * 2 / n).astype("f").astype(float), f)
        b = filtered(m, views, 0.14, 14)
        if not np.isfinite(b.vertices).all():
            raise ValueError("Invalid vertex coordinates")
        before = errors(m, views)
        after = errors(b, views)
        if any((a & ~p).any() for a, p in zip(after, before)):
            raise ValueError("Introduced new silhouette errors")

        def area(x):
            a, c, d = x[f.T]
            return np.cross(c - a, d - a)

        normal = area(m.vertices)
        if np.any((area(b.vertices) * normal).sum(1) < 0.05 * (normal * normal).sum(1)):
            raise ValueError("Unstable faces")
        info.update(filtered=True, before=report["mask_errors"])
        report["mask_errors"] = [int(x.sum()) for x in after]
        return b.vertices * (n / 2), f, history, extra
    except (ValueError, np.linalg.LinAlgError) as e:
        info.update(filtered=False, reason=str(e)[:120])
        return result
