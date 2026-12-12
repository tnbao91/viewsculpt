import numpy as np
from scipy.ndimage import gaussian_filter as blur
from scipy.sparse import diags, eye, kron


def recover(p, C, res, weight, delta, region=np.s_[:, :]):
    # Jacobian of quadratic lighting w.r.t. local depth slopes.
    x, y, z = p.transpose(2, 0, 1)
    jx = C[0] + C[3] * y + C[4] * z + 2 * C[6] * x
    jy = C[1] + C[3] * x + C[5] * z - 2 * C[6] * y
    jz = C[2] + C[4] * x + C[5] * y + 6 * C[7] * z
    proj = x * jx + y * jy + z * jz
    dx = -(jx - x * proj) * z
    dy = (jy - y * proj) * z
    shape = dx[region].shape

    def cut(v):
        return v[region].flatten()

    def op(n):
        return diags([-np.ones(n - 1), np.ones(n - 1)], [-1, 1], shape=(n, n)) * 0.5

    X = kron(eye(shape[0]), op(shape[1]), format="csr")
    Y = kron(op(shape[0]), eye(shape[1]), format="csr")
    wt = cut(weight)
    J = diags(cut(dx) * wt) @ X + diags(cut(dy) * wt) @ Y
    b = J.T @ (cut(blur(res, 0.52) - blur(res, 4)) * wt) + 42 * (
        X.T @ cut(delta[:, :, 0]) + Y.T @ cut(delta[:, :, 1])
    )

    def lap(n):
        return diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])

    L = kron(eye(shape[0]), lap(shape[1]), format="csr") + kron(
        lap(shape[0]), eye(shape[1]), format="csr"
    )

    def A(v):
        return J.T @ (J @ v) + 42 * (L @ v) + 18 * v + 12 * (L @ (L @ v))

    v = np.zeros_like(b)
    r = b.copy()
    q = r.copy()
    for _ in range(18):
        aq = A(q)
        rr = np.sum(r * r)
        alpha = rr / (np.sum(q * aq) + 1.0e-14)
        v += alpha * q
        r -= alpha * aq
        q = r + np.sum(r * r) / (rr + 1.0e-14) * q
    d = np.zeros_like(res)
    d[region] = v.reshape(shape)
    return d
