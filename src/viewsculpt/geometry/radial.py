"""Optional rotational-symmetry prior for near-circular matte reliefs."""

import numpy as np
from scipy import ndimage as nd


def radial(view):
    y, x = np.where(view.mask)
    if len(y) < 512:
        return None
    area = len(y)
    R = np.sqrt(area / np.pi)
    if (
        area / (np.ptp(x) + 1) / (np.ptp(y) + 1) < 0.72
        or abs(np.ptp(x) - np.ptp(y)) > 0.055 * R
    ):
        return None
    dy, dx = np.indices(view.mask.shape)
    dx = dx - x.mean()
    dy = y.mean() - dy
    radius = np.hypot(dx, dy)
    r = radius[y, x]
    if ((radius < R) ^ view.mask).sum() / area > 0.036:
        return None
    p = np.stack([dx[y, x], dy[y, x]], 1) / np.maximum(1, r[:, None])
    if view.normal is None:
        return None
    N = view.normal[y, x]
    if np.median(abs(N[:, 0] * p[:, 1] - N[:, 1] * p[:, 0])) > 0.14:
        return None
    gray = view.rgb[y, x] @ [0.299, 0.587, 0.114]
    front = N[:, 2] > 0.965
    if front.mean() < 0.28:
        return None
    ambient = np.percentile(gray, 0.4)
    axial = np.median(gray[front]) - ambient
    lateral = np.sqrt(max(0, (np.percentile(gray, 99.96) - ambient) ** 2 - axial**2))
    if min(axial, lateral) < 12:
        return None
    light = np.linalg.lstsq(np.c_[N, np.ones(len(y))], gray, rcond=None)[0][:2]
    light_axis = p @ (light / max(np.linalg.norm(light), 1e-6))
    theta = np.linspace(-1.37, 1.37, 181)
    slopes = np.tan(theta)
    profile = np.zeros(int(np.ceil(R)) + 2)
    for k in range(2, len(profile) - 1):
        use = abs(r - k) < 0.67
        if use.sum() < 10:
            continue
        observed = gray[use] - ambient
        estimate = np.maximum(
            0, axial * np.cos(theta) + lateral * light_axis[use, None] * np.sin(theta)
        )
        # Ignore localized ornament and specular outliers.
        error = np.minimum(abs(estimate - observed[:, None]), 0.32 * axial)
        profile[k] = -slopes[np.argmin(error.mean(0))]
    z = np.cumsum(profile)
    return np.interp(radius, np.arange(len(z)) + 0.5, z)


def planar(view):
    """Single diffuse light, planar base, nearly constant albedo. Abstain otherwise."""
    from ..inputs.images import unit

    m = nd.binary_erosion(view.mask, iterations=3)
    if m.sum() < 512:
        return None
    rgb = view.rgb.astype(float)
    intensity = rgb @ [0.299, 0.587, 0.114]
    if np.mean(np.std(rgb[m] / np.maximum(1, intensity[m, None]), axis=0)) > 0.08:
        return None
    N = view.normal
    lo, base, peak = np.percentile(intensity[m], [0.25, 50, 99.95])
    if min(peak - base, base - lo) < 16 or (abs(intensity[m] - base) < 3).mean() < 0.22:
        return None
    A = np.linalg.lstsq(np.c_[N[m], np.ones(m.sum())], intensity[m], rcond=None)[0]
    from ..refinement.relief import bevel_solve

    depth = bevel_solve(view, intensity, lo, base, peak, A[:2])
    if depth is not None:
        return depth
    if np.corrcoef(N[m] @ A[:3], intensity[m])[0, 1] < 0.65:
        return None
    axial = (base - lo) / (peak - lo)
    light = np.r_[unit(A[:2]) * np.sqrt(1 - axial**2), axial]
    # Project the estimated normal onto the cone consistent with the intensity.
    # A finite minimum slope prevents collapse of small concavities.
    tilt = N[:, :, :2] - np.median(N[m & (abs(intensity - base) < 3), :2], axis=0)
    seed = unit(np.dstack([tilt * 1.65, N[:, :, 2]]))
    cos = np.clip((intensity - lo) / (peak - lo), 0, 1)
    axis = unit(seed - (seed @ light)[:, :, None] * light)
    corrected = unit(
        light * cos[:, :, None] + axis * np.sqrt(1 - cos * cos)[:, :, None]
    )
    reliable = m & (corrected[:, :, 2] > 0.35)
    return np.where(reliable[:, :, None], corrected, N)
