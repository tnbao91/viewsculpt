"""Probe an upward circular recess using the signed shading pattern on concentric rings."""

import numpy as np
from lamp import at, lights
from model_audit import names
from scipy import ndimage as nd
from scipy.optimize import least_squares

from viewsculpt import Mesh, prepare


def profile(mesh, views, calibration=None):
    top = next(v for v in views if v.name == "top")
    inside = nd.distance_transform_edt(top.mask)
    cy, cx = np.unravel_index(inside.argmax(), inside.shape)
    r = inside.max()
    if r < 15:
        raise ValueError("small")
    y, x = np.where(top.mask & ~nd.binary_erosion(top.mask))
    fit = least_squares(
        lambda p: np.hypot(x - p[0], y - p[1]) - p[2],
        [cx, cy, r],
        loss="cauchy",
        f_scale=1,
    )
    x, y, r = fit.x
    if abs(r - inside.max()) > 2:
        raise ValueError("not circular")
    phi = np.arange(96) * np.pi / 48
    radii = np.arange(1, r, 0.5)
    xx = x + np.outer(radii, np.cos(phi))
    yy = y + np.outer(radii, np.sin(phi))
    val = nd.map_coordinates(top.rgb.mean(2), [yy, xx], order=1)
    angles = np.arange(-90, 91)
    t = np.deg2rad(angles)[:, None]
    # Positive tilt indicates an inward-facing normal.
    lit, dark = at(lights(mesh, views), "top")
    # A nearly cylindrical exterior weakly constrains vertical lighting.
    # Estimate the azimuth independently using the dominant circular harmonic.
    harmonic = val @ np.stack([-np.cos(phi), np.sin(phi)], 1) / 48
    _, vectors = np.linalg.eigh(harmonic.T @ harmonic)
    axis = vectors[:, -1]
    axis *= np.sign(axis @ lit[:2])
    if abs(axis @ lit[:2]) < 0.985 * np.linalg.norm(lit[:2]):
        idx = np.argmin(np.median(val, axis=1))
        lo, hi = np.percentile(val[idx], [5, 99])
        center = np.median(val[:4])
        if hi - lo > 30 and center > lo + 25:
            lit = np.r_[axis * (hi - lo), center - lo, lo]
            dark = np.r_[0.0, 0.0, dark[2], lo]
    if calibration is not None:
        calibration["top"] = (lit, dark)
    pred = np.maximum(
        *[
            g[3]
            + g[2] * np.cos(t)
            + np.sin(t) * (g[1] * np.sin(phi) - g[0] * np.cos(phi))
            for g in [lit, dark]
        ]
    )
    costs = np.mean(np.minimum(35, abs(val[:, None, :] - pred[None])), 2)
    ids = costs.argmin(1)
    return [x, y, r], radii, angles[ids], costs.min(1)


if __name__ == "__main__":
    from warp_objects import root

    folder = root / "mug"
    v = prepare({k: folder / (k + ".png") for k in names}, 192, aligned=True)
    m = Mesh.load(folder / "build/candidate.glb")
    c, r, t, e = profile(m, v)
    print(c, np.c_[r, t, e].round(1)[-42:])
