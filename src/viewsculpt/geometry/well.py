"""Infer a narrow cylindrical opening. Floor depth is not observed."""

import numpy as np

from ..fusion.sweep import illumination
from ..mesh import Mesh
from . import deep


def opening(gray, cx, cy, r, lit):
    y, x = np.indices(gray.shape)
    rho = np.hypot(x - cx, y - cy)
    core = gray[rho < 0.4 * r]
    flat = np.median(core)
    if np.std(core) > 2 or abs(lit[2] + lit[3] - flat) > 6:
        raise ValueError("Unconfirmed level floor")
    # A recessed lip tilts towards the axis. A raised disk reverses this signal.
    direction = ((cx - x) * lit[0] + (y - cy) * lit[1]) / np.maximum(rho, 1e-6)
    grid = np.arange(0.52 * r, r - 4, 0.1)
    if not len(grid):
        raise ValueError("Small rim")
    bins = np.rint(10 * rho).astype(int)
    peak = np.abs(gray - flat)
    sums = np.bincount(bins.ravel(), peak.ravel())
    counts = np.bincount(bins.ravel())

    def band(a):
        return np.convolve(a, np.ones(9), "same")[np.rint(10 * grid).astype(int)]

    strength = band(sums) / np.maximum(1, band(counts))
    q = grid[np.argmax(strength)]
    if strength.max() < 36 or q < 0.55 * r or q > r - 5.5:
        raise ValueError("No narrow vertical lip")
    use = abs(rho - q) < 0.65
    if not np.std(gray[use]) > 1 or np.corrcoef(direction[use], gray[use])[0, 1] < 0.68:
        raise ValueError("Wrong lip orientation")
    sides = abs(direction) > 0.65 * np.linalg.norm(lit[:2])
    for sign in (-1, 1):
        select = sides & (abs(rho - q - sign * 1.35) < 0.45)
        if np.mean((gray[select] - flat) * np.sign(direction[select])) < 7:
            raise ValueError("Missing rounded shoulder")
    if np.percentile(peak[rho < q - 3.8], 95) > 3:
        raise ValueError("Floor has other features")
    return q, rho


def profile(gray, cx, cy, rho, radius, lit, dark):
    from scipy.optimize import least_squares

    y, x = np.where(abs(rho - radius) < 3)
    distances = rho[y, x]
    direction = np.c_[(cx - x) / distances, (y - cy) / distances]

    def residual(a):
        center, spread, shape, amplitude = a
        t = abs(distances - center) / spread
        angle = amplitude * np.exp(-(t**shape))
        normals = np.c_[direction * np.sin(angle)[:, None], np.cos(angle)]
        pred = np.maximum(normals @ lit[:3] + lit[3], normals @ dark[:3] + dark[3])
        return pred - gray[y, x]

    fit = least_squares(
        residual,
        [radius, 1, 1.25, 1.45],
        bounds=([radius - 0.5, 0.6, 0.8, 1.25], [radius + 0.5, 2.2, 2, 1.57]),
        loss="soft_l1",
        f_scale=5,
    )
    radius, spread, shape, amplitude = fit.x
    if np.median(abs(fit.fun)) > 6:
        raise ValueError("Lip shading mismatch")
    u = np.linspace(0, 2.3, 12)
    t = (u[1:] + u[:-1]) * 0.5
    slope = np.tan(amplitude * np.exp(-((t / spread) ** shape)))

    # Match interpolated vertex normals, including the long near-vertical wall.
    # Inner and outer shoulders share a monotone profile.
    def loss(delta):
        slope = np.exp(delta)
        q = np.arctan((slope[:-1] + slope[1:]) / 2)
        q = np.r_[np.pi / 2, q, 0]
        d = np.maximum(abs(distances - radius) - 0.01, 0)
        angle = np.arctan2(np.interp(d, u, np.sin(q)), np.interp(d, u, np.cos(q)))
        normals = np.c_[direction * np.sin(angle)[:, None], np.cos(angle)]
        pred = np.maximum(normals @ lit[:3] + lit[3], normals @ dark[:3] + dark[3])
        return np.r_[
            pred - gray[y, x], 4 * np.diff(delta), 8 * np.maximum(0, np.diff(delta))
        ]

    opt = least_squares(
        loss,
        np.log(np.clip(slope, 0.005, 6)),
        bounds=(-6, 2),
        loss="soft_l1",
        f_scale=4,
        max_nfev=25,
    )
    slope = np.exp(opt.x)
    v = np.r_[np.cumsum((np.diff(u) * slope)[::-1])[::-1], 0]
    return radius, u, v


def refine(m, vs, fraction=None):
    if m.colors is not None:
        raise ValueError("Repair before painting")
    cx, cy, r = deep.body(vs)
    top = next(v for v in vs if v.name == "top")
    n = len(top.mask)
    gray = top.rgb.mean(2)
    m = Mesh(m.vertices.astype("f").astype(float), m.faces)
    lit, dark = illumination(m, vs)[2]
    radius, rho = opening(gray, cx, cy, r, lit)
    radius, u, v = profile(gray, cx, cy, rho, radius, lit, dark)
    mid = (n - 1) / 2
    sides = [np.where(v.mask)[0] for v in vs if v.name != "top"]
    rim = mid + 0.4 - np.median([a.min() for a in sides])
    height = np.median([np.ptp(a) + 1 for a in sides])
    before = m.render("top", n)
    core = rho < radius - 3
    if np.median(before[0][core]) < rim - 0.25 * height:
        raise ValueError("Existing deep interior")
    bottom = -m.render("bottom", n)[0][::-1][rho < radius + 1]
    wall = r - radius
    depth = height - wall if fraction is None else height * fraction
    if not max(6, 2 * v[0] + 1) < depth < rim - np.max(bottom) - 1:
        raise ValueError("Unsafe floor clearance")
    if wall < 5:
        raise ValueError("Rim too thin")
    rad = np.r_[1, radius - 0.01 - u[::-1], radius + 0.01 + u, r - 1]
    z = np.r_[-depth, -depth + v[::-1], -v, 0]
    ring = abs(rho - radius) < 3

    def error(render):
        normal = render[1][ring]
        g = np.maximum(normal @ lit[:3] + lit[3], normal @ dark[:3] + dark[3])
        return float(np.minimum(abs(g - gray[ring]), 60).mean())

    old = error(before)
    b = deep.replace(m, n, cx, cy, r, rim, rad, z, 3, seam=r - 2.8)
    deep.validate(m, b, n, rho, r, max_rim_retreat=0.5)
    new = error(b.render("top", n))
    if not new < min(7, old + 2):
        raise ValueError(f"Weak lip evidence {old:.2f} to {new:.2f}")
    return b, dict(
        selected=True,
        depth_source="base as thick as wall" if fraction is None else "user fraction",
        depth_observed=False,
        height_px=float(height),
        depth_px=float(depth),
        radius_px=float(radius),
        wall_px=float(wall),
        lip_before=old,
        lip_after=new,
    )
