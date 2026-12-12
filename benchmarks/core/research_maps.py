"""Read archived arrays only. This module never runs an inference engine."""

import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from viewsculpt.inputs.images import unit


def infer(rgb, model=None, cache=None):
    directory = Path(cache or ".")
    path = directory / (hashlib.sha256(rgb.tobytes()).hexdigest() + ".small.npz")
    if not path.is_file():
        raise FileNotFoundError(
            f"Historical experiment requires archived maps at {path}"
        )
    with np.load(path) as data:
        return data["normal"], data["depth"]


def _read_prediction(path, n):
    with np.load(path) as raw:
        normal = nd.zoom(raw["normal"], (n / 960, n / 960, 1), order=1) * [1, -1, -1]
        pts = nd.zoom(raw["points"], (n / 960, n / 960, 1), order=1)
    # Estimate local XY scale from projection rays rather than assuming focal length.
    z = pts[:, :, 2]
    slope = np.diff(pts[:, :, 0] / np.maximum(z, 1e-5), axis=1)
    scale = max(1e-6, float(np.median(slope)) * float(np.median(z)))
    return unit(normal), -z / scale


def predict(view, model, tiles=1, cache=None):
    rgb = view.rgb.copy()
    rgb[~view.mask] = 230
    view.normal, view.depth = infer(rgb, model, cache)
    if tiles <= 1:
        return
    n = len(rgb)
    side = min(n, int(np.ceil(1.28 * n / tiles)))
    x = np.linspace(-1, 1, side)
    window = np.maximum(0, 1 - x * x)
    window = np.outer(window, window) ** 2
    total = view.normal * 0.3
    for y in np.linspace(0, n - side, tiles).astype(int):
        for x0 in np.linspace(0, n - side, tiles).astype(int):
            sl = np.s_[y : y + side, x0 : x0 + side]
            if view.mask[sl].mean() < 0.06:
                continue
            local, _ = infer(rgb[sl], model, cache)
            confident = np.clip(
                (np.sum(local * view.normal[sl], axis=2) - 0.25) * 2, 0, 1
            )
            total[sl] += local * (window * confident)[:, :, None]
    view.normal = unit(total)
