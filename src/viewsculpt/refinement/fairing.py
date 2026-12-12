"""Local multi-view normal integration in a radial chart."""

import numpy as np
from scipy.ndimage import binary_erosion, map_coordinates
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import spsolve

from ..geometry.imprint import profile
from ..mesh import Mesh, normals


def propose(m, vs, fit):
    origin, r, R, q, name, err, lights = fit
    n = len(vs[0].mask)
    v = m.vertices * n / 2 - origin
    x, y, z = (v @ R.T).T
    rho = np.hypot(x, z)
    s = r * np.arctan2(x, z)
    u, h, w, length = q[:4]
    a, b = s - u, y - h
    if len(q) == 7:
        c, t = np.cos(q[5]), np.sin(q[5])
        a, b = c * a - t * b, t * a + c * b
    extent = np.hypot(a / w, b / length)
    cut = (extent < 2.8) & (abs(rho - r) < 0.19 * r)
    direction = np.c_[np.sin(s / r), np.zeros(len(v)), np.cos(s / r)] @ R
    cut &= (direction * normals(v, m.faces)).sum(1) > 0.55
    if len(m.faces) == 2 * len(m.vertices):
        from ..geometry.grip import field
        from ..geometry.grip import fit as grip

        cut &= field(v, grip(m, vs)[3]) > 2
    idx = np.flatnonzero(cut)
    if len(idx) < 80 or len(idx) > 0.31 * len(v):
        raise ValueError("Invalid patch")
    faces = m.faces[cut[m.faces].any(1)]
    i, j = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    keep = cut[i]
    i, j = i[keep], j[keep]
    # Weighted tangent plane at each vertex. D and E differentiate a
    # scalar field along arc length and height on the unwrapped wall.
    a, b = s[j] - s[i], y[j] - y[i]
    wt = 1 / np.maximum(0.3, a * a + b * b)

    def sum1(d):
        return np.bincount(i, d, minlength=len(v))

    xx = sum1(wt * a * a)
    xy = sum1(wt * a * b)
    yy = sum1(wt * b * b)
    det = xx * yy - xy**2
    if min(det[idx]) < 1e-6:
        raise ValueError("Degenerate tangent")

    def mat(d):
        A = coo_matrix((d, (i, j)), shape=(len(v),) * 2).tocsr()
        return (A - diags(sum1(d)))[idx]

    D = mat(wt * (yy[i] * a - xy[i] * b) / det[i])
    E = mat(wt * (xx[i] * b - xy[i] * a) / det[i])
    L = mat(np.sqrt(wt) / sum1(np.sqrt(wt))[i])
    # Fit deviation from a coarse shape, allowing lighting and structure errors.
    target = profile(q, s, y)[0]
    base = rho - r
    v0 = v.copy()
    T = np.c_[np.cos(s[idx] / r), np.zeros(len(idx)), -np.sin(s[idx] / r)] @ R
    A = direction[idx]
    # Fade the profile prior into an anchor on the original surface.
    edge = np.clip((extent[idx] - 1.35) / 1.35, 0, 1)
    edge = edge**2 * (3 - 2 * edge)
    weight = 10 * (1 - edge)
    stay = 5 + edge * 20
    prior = diags(weight)
    smooth = 70 * L[:, idx]
    ds, dy = D[:, idx], E[:, idx]
    # Each iteration linearizes the image response to a change in the two
    # local slopes. Solve for a single radial displacement per vertex.
    depths = {view.name: m.render(view.name, n)[0] for view in vs if view.name != "top"}
    for _ in range(3):
        terms = [smooth, prior, diags(stay)]
        rhs = [
            -70 * (L @ (rho - r - target)),
            weight * (target[idx] - (rho[idx] - r)),
            stay * (base[idx] - (rho[idx] - r)),
        ]
        normal = normals(v, m.faces)[idx]
        for view in vs:
            if view.name == "top":
                continue
            P = view.R
            facing = normal @ P[2]
            if max(facing) < 0.25:
                continue
            pts = (v[idx] + origin) @ P.T
            rc = (n - 1) / 2 + np.array([-pts[:, 1], pts[:, 0]])
            zbuf = depths[view.name]
            ok = (
                (facing > 0.32)
                & (
                    map_coordinates(
                        binary_erosion(view.mask).astype(float), rc, order=1
                    )
                    > 0.99
                )
                & (abs(map_coordinates(zbuf, rc, order=0) - pts[:, 2]) < 2)
            )
            if ok.sum() < 25:
                continue
            rgb = view.rgb.mean(2)
            image = map_coordinates(rgb, rc, order=1)
            lit, dark = lights
            light = P.T @ lit[:3]
            pred = normal @ light + lit[3]
            ok &= pred > normal @ (P.T @ dark[:3]) + dark[3] + 2
            residual = image - pred
            light = light - (normal @ light)[:, None] * normal
            alpha = (normal * A).sum(1)
            g = -alpha * (light * T).sum(1) * r / rho[idx]
            k = -alpha * light[:, 1]
            scale = (
                ok * np.sqrt(np.maximum(0, facing)) / (1 + (residual / 9) ** 2) ** 0.25
            )
            terms.append(diags(g * scale) @ ds + diags(k * scale) @ dy)
            rhs.append(scale * residual)
        J = vstack(terms, format="csr")
        shift = spsolve((J.T @ J).tocsc(), J.T @ np.concatenate(rhs))
        rho[idx] += np.clip(shift, -0.8, 0.8)
        v[idx] = v0[idx] + (rho[idx] - r - base[idx])[:, None] * A
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite normal integration")
    out = m.vertices.copy()
    out[idx] = (v[idx] + origin) * 2 / n
    return Mesh(out.astype("f").astype(float), m.faces)


def pin(m, proposal, vs):
    """Freeze faces creating new mask errors, easing out over five pixels."""
    from scipy.spatial import cKDTree

    from ..fusion.clay_math import fragments

    n = len(vs[0].mask)
    v = m.vertices * n / 2
    anchors = []
    for view in vs:
        old = fragments(v @ view.R.T, m.faces, n)[0]
        new = fragments(proposal.vertices @ (view.R.T * n / 2), m.faces, n)[0]
        lost = ((old >= 0) == view.mask) & ((new >= 0) != view.mask)
        if lost.any():
            ids = np.maximum(old[lost], new[lost])
            anchors.extend(m.faces[ids].ravel())
    if not anchors:
        return proposal
    d = cKDTree(v[np.unique(anchors)]).query(v)[0]
    t = np.clip(d / 5, 0, 1)
    out = m.vertices + (proposal.vertices - m.vertices) * (t * t * (3 - 2 * t))[:, None]
    return Mesh(out.astype("f").astype(float), m.faces)


def improve(m, vs, fit):
    from ..mesh.surface import conflicts

    candidate = pin(m, propose(m, vs, fit), vs)
    lit, dark = fit[-1]
    gains = {}
    for view in vs:

        def loss(obj):
            d, N = obj.render(view.name, len(view.mask))
            fg = np.isfinite(d)
            pred = np.maximum(N @ lit[:3] + lit[3], N @ dark[:3] + dark[3])
            appearance = np.minimum(abs(pred - view.rgb.mean(2)), 50)
            return np.where(fg & view.mask, appearance, 50 * (fg ^ view.mask)).sum(), fg

        before, old = loss(m)
        after, new = loss(candidate)
        if np.any((new != view.mask) & (old == view.mask)):
            raise ValueError("New silhouette error")
        gains[view.name] = float(before - after)
    sides = [gain for name, gain in gains.items() if name != "top"]
    if min(gains.values()) < -30 or sorted(sides)[-2] < 30 or sum(sides) < 300:
        raise ValueError("Weak multi-view evidence")
    if len(conflicts(candidate.vertices, m.faces)[0]):
        raise ValueError("Surface intersection")
    return candidate, gains
