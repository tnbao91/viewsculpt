"""Experimental detail refinement using diffuse shading. No reference mesh input."""

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg

from viewsculpt import Mesh
from viewsculpt.clay_math import light as light
from viewsculpt.mesh import normals, render
from viewsculpt.refine import lookup


def divide(mesh, marked):
    """Split selected edges once, including the incident transition faces."""
    v, f = mesh.vertices, mesh.faces
    raw = np.stack([f, np.roll(f, -1, axis=1)], -1).reshape(-1, 2)
    edges, idx = np.unique(np.sort(raw, axis=1), axis=0, return_inverse=True)
    use = marked[edges].any(1)
    indices = np.where(use, len(v) + np.cumsum(use) - 1, -1)[idx].reshape(-1, 3)
    out = []
    count = (indices >= 0).sum(1)
    for k in range(4):
        take = count == k
        tri, mid = f[take], indices[take]
        if not len(tri):
            continue
        if not k:
            out.append(tri)
            continue
        if k < 3:
            r = np.argmax(mid >= 0 if k == 1 else mid < 0, axis=1)
            order = (r[:, None] + np.arange(3)) % 3
            tri = np.take_along_axis(tri, order, axis=1)
            mid = np.take_along_axis(mid, order, axis=1)
        a, b, c = tri.T
        x, y, z = mid.T
        if k == 1:
            out.extend((np.c_[a, x, c], np.c_[x, b, c]))
        elif k == 2:
            out.extend((np.c_[a, b, y], np.c_[a, y, z], np.c_[z, y, c]))
        else:
            out.extend((np.c_[a, x, z], np.c_[x, b, y], np.c_[z, y, c], np.c_[x, y, z]))
    return Mesh(np.vstack([v, v[edges[use]].mean(1)]), np.vstack(out).astype("i"))


def project(v, f, n, view):
    size = len(view.mask)
    z, p = render(v, f, view.R, size, n)
    cam = v @ view.R.T
    uv = [(size - 1) / 2 - cam[:, 1], (size - 1) / 2 + cam[:, 0]]
    inside = nd.binary_erosion(view.mask & np.isfinite(z), iterations=2)
    gap = np.abs(lookup(np.where(np.isfinite(z), z, -size), uv) - cam[:, 2])
    visible = (
        (gap < 1.25) & (n @ view.R[2] > 0.38) & (lookup(inside.astype(float), uv) > 0.8)
    )
    return p, uv, inside, visible


def mark(mesh, views):
    n = normals(mesh.vertices, mesh.faces)
    marked = np.zeros(len(n), bool)
    for view in views:
        s = len(view.mask)
        _, uv, inside, visible = project(mesh.vertices * (s / 2), mesh.faces, n, view)
        gray = view.rgb.mean(2)
        high = np.abs(gray - nd.gaussian_filter(gray, 1.35))
        peak = nd.maximum_filter(np.where(inside, high, 0), size=5)
        marked |= visible & (lookup(peak, uv) > 10)
    return marked


def directional_gray(image, mask):
    # Estimate the tangent of local contrast in image coordinates. Interpolate
    # over short gaps along that tangent only in reliably oriented regions.
    image = image.astype(float)

    def smooth(a):
        return nd.gaussian_filter(a, 2.4)

    dy, dx = np.gradient(nd.gaussian_filter(image, 0.75))
    a, b, c = smooth(dx * dx), smooth(dy * dy), smooth(dx * dy)
    theta = 0.5 * np.arctan2(2 * c, a - b)
    weight = (
        np.hypot(a - b, 2 * c) / (a + b + 18) * nd.binary_erosion(mask, iterations=4)
    )
    y, x = np.indices(image.shape)
    total = image.copy()
    count = 1.0
    for offset in [-3, -2, -1, 1, 2, 3]:
        coef = np.exp(-0.5 * (offset / 1.65) ** 2)
        total += coef * lookup(
            image, [y + offset * np.cos(theta), x - offset * np.sin(theta)]
        )
        count += coef
    return image + weight * (total / count - image)


def solve(mesh, views, steps=3, bending=0.0, directional=False):
    size = len(views[0].mask)
    f = mesh.faces
    v = mesh.vertices * (size / 2)
    i, j, k = f.ravel(), np.roll(f, -1, axis=1).ravel(), np.roll(f, -2, axis=1).ravel()
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    degree = A.sum(1).A1

    def lap(x):
        return x - A @ x / np.maximum(degree, 1)

    def cross(x):
        a, b, c = x[f.T]
        return np.cross(b - a, c - a)

    reference = cross(v)
    images = [
        directional_gray(view.rgb.mean(2), view.mask)
        if directional
        else view.rgb.mean(2)
        for view in views
    ]
    for step in range(steps):
        n = normals(v, f)
        area = np.bincount(
            i, np.repeat(np.linalg.norm(cross(v), axis=1), 3), minlength=len(v)
        )
        # The sum of face normals at vertex i is the oriented one-ring area.
        # Moving neighbor j along its normal changes it by n_j cross (v_k-v_i).
        edge = np.cross(n[j], v[k] - v[i])
        rev = np.cross(v[j] - v[i], n[k])
        matrices = []
        rhs = np.zeros(len(v))
        for view, gray in zip(views, images):
            p, uv, inside, visible = project(v, f, n, view)
            c, floor = light(p, gray, inside)
            intensity = p @ c[:3] + c[3]
            residual = np.where(inside, gray - np.maximum(intensity, floor), 0)
            high = residual - nd.gaussian_filter(residual, 3)
            w = visible * np.clip((n @ view.R[2] - 0.35) / 0.45, 0, 1)
            w *= np.clip((lookup(intensity, uv) - floor + 12) / 20, 0.1, 1)
            g = view.R.T @ c[:3]
            grad = (g - (n @ g)[:, None] * n) * ((w / np.maximum(area, 0.01))[:, None])
            val = np.r_[np.sum(grad[i] * edge, axis=1), np.sum(grad[i] * rev, axis=1)]
            J = coo_matrix((val, (np.r_[i, i], np.r_[j, k])), shape=A.shape).tocsr()
            J.eliminate_zeros()
            rhs += J.T @ (w * np.clip(lookup(high, uv), -60, 60))
            matrices.append(J)
        from scipy.sparse.linalg import LinearOperator

        if bending:
            # Penalize the final surface curvature, not just displacement variation.
            curvature = np.sum((v - A @ v / np.maximum(1, degree[:, None])) * n, axis=1)
            rhs -= bending * (curvature - A.T @ (curvature / np.maximum(1, degree)))

        def op(x):
            delta = lap(x)
            return (
                sum(J.T @ (J @ x) for J in matrices)
                + 65 * x
                + (180 + bending) * (delta - A.T @ (delta / np.maximum(1, degree)))
            )

        d, code = cg(
            LinearOperator(A.shape, matvec=op, dtype=float), rhs, maxiter=45, rtol=0.005
        )
        if code < 0 or not np.isfinite(d).all():
            raise ValueError("Failed displacement solve")
        d = np.clip(d * 0.85, -0.7, 0.7)
        for _ in range(25):
            candidate = v + n * d[:, None]
            bad = (reference * cross(candidate)).sum(1) < 0.12 * (reference**2).sum(1)
            if not bad.any():
                break
            d[np.unique(f[bad])] *= 0.5
        else:
            break
        v = candidate
    return Mesh(v * 2 / size, f)
