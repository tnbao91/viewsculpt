"""Resolve concave/convex ambiguity on a matte plate using the exterior bevel."""

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import cg

from ..inputs.images import unit


def bevel_solve(view, gray, ambient, level, peak, seed_light):
    dist = nd.distance_transform_edt(view.mask)
    dy, dx = np.gradient(nd.gaussian_filter(dist, 1.0))
    edge = (dist > 0) & (dist <= 1.45)
    if edge.sum() < 64:
        return None
    B = np.c_[-dx[edge], dy[edge], np.ones(edge.sum())]
    coef = np.linalg.lstsq(B, gray[edge], rcond=None)[0]
    if np.linalg.norm(coef[:2]) < 12 or np.std(gray[edge] - B @ coef) > 0.85 * np.std(
        gray[edge]
    ):
        return None
    direction = unit(coef[:2])
    if direction @ unit(seed_light) > 0.4:
        return None
    light_z = (level - ambient) / (peak - ambient)
    light_x, light_y = direction * np.sqrt(1 - light_z**2)
    weight = np.clip((dist - 2) / 2.0, 0, 1)
    goal = np.clip((gray - ambient) / (peak - ambient), 0, 1)
    n = len(gray)
    # Solve on a reduced field on large inputs to bound sparse-memory cost.
    if n > 256:
        r = 256 / n
        goal = nd.zoom(goal, r, order=1)
        weight = nd.zoom(weight, r, order=1)
        n = 256
    D = diags([-np.ones(n - 1), np.ones(n - 1)], [-1, 1], shape=(n, n)) * 0.5
    X = kron(eye(n), D, format="csr")
    Y = kron(D, eye(n), format="csr")
    L = diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    L = kron(eye(n), L, format="csr") + kron(L, eye(n), format="csr")
    target = goal.ravel()
    w = weight.ravel()
    H = 0.004 * L + 0.001 * (L @ L) + diags(0.000003 + (1 - w) * 0.25)
    z = np.zeros(n * n)
    for i in range(12):
        x, y = X @ z, Y @ z
        r = 1 / np.sqrt(1 + x * x + y * y)
        brightness = (light_z - light_x * x + light_y * y) * r
        J = (
            diags((-light_x * r - brightness * x * r * r) * w) @ X
            + diags((light_y * r - brightness * y * r * r) * w) @ Y
        )
        rhs = J.T @ (w * (target - brightness)) - H @ z
        step, code = cg(J.T @ J + H + eye(n * n) * 0.00004, rhs, maxiter=180, rtol=1e-4)
        if code < 0 or not np.isfinite(step).all():
            return None
        z += 0.82 * step
    z = z.reshape(n, n)
    if n < len(gray):
        z = nd.zoom(z, len(gray) / n, order=3) * len(gray) / n
    return z
