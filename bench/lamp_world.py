"""Infer a fixed world-space light from three or more agreeing camera views."""

import numpy as np


def consensus(views, data):
    axes = []
    for view, (*_, lit, dark) in zip(views, data, strict=True):
        axis = view.R.T @ (lit[:3] - dark[:3])
        length = np.linalg.norm(axis)
        if length >= 35:
            axes.append(axis / length)
    if len(axes) < 3:
        return None
    axes = np.array(axes)
    # Agreement must include at least three bright views.
    support = axes @ axes.T > np.cos(np.deg2rad(15))
    mask = support[support.sum(1).argmax()]
    if mask.sum() < 3:
        return None
    d = axes[mask].mean(0)
    return d / np.linalg.norm(d)


def fit_world(mesh, views, data, direction):
    result = []
    for v, row in zip(views, data, strict=True):
        R, img, mask, *_ = row
        z, p = mesh.render(v.name, len(mask))
        ok = mask & np.isfinite(z)
        if ok.sum() < 150:
            result.append(row)
            continue
        d = R @ direction
        dots = np.maximum(0, p[ok] @ d)
        x = np.stack([dots, p[ok, 2], np.ones(len(dots))], 1)
        b = img[ok]
        weight = np.ones(len(x))
        for i in range(6):
            slope, fill, ambient = np.linalg.lstsq(
                x * weight[:, None], b * weight, rcond=1.0e-5
            )[0]
            err = b - x @ [slope, fill, ambient]
            weight = 1 / np.sqrt(1 + (err / 6) ** 2)
        if not (20 < slope < 240 and -15 < fill < 70 and 0 < ambient < 220):
            result.append(row)
            continue
        dark = np.array([0.0, 0.0, fill, ambient])
        lit = dark + np.r_[slope * d, 0.0]
        result.append((R, img, mask, lit, dark))
    return result
