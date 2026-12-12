"""Orthographic views. World +X right, +Y up, +Z toward the front camera."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROT = {
    key: np.asarray(rows, float)
    for key, rows in {
        "front": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "left": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        "right": [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
        "back": [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        "top": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        "bottom": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    }.items()
}


def unit(a):
    return a / np.maximum(1e-7, np.linalg.norm(a, axis=-1, keepdims=True))


def _rgba(image):
    if isinstance(image, (str, Path)):
        image = ImageOps.exif_transpose(Image.open(image))
    elif not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    return np.asarray(image.convert("RGBA"))


def load(image, mask=None):
    arr = _rgba(image)
    rgb = arr[:, :, :3].copy()
    if mask is not None:
        if isinstance(mask, (str, Path)):
            mask = Image.open(mask).convert("L")
        m = np.asarray(mask) > 0
        if m.shape != arr.shape[:2]:
            raise ValueError("Mask dimensions must match the image")
    elif arr[:, :, 3].min() < 128:
        m = arr[:, :, 3] >= 128
    else:
        rim = np.vstack([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bg = np.median(rim, axis=0)
        deviation = np.linalg.norm(rim - bg, axis=1)
        threshold = max(12, np.percentile(deviation, 70) * 2.5)
        if threshold > 80:
            raise ValueError("Background is not uniform. Supply alpha or a mask.")
        m = np.linalg.norm(rgb - bg, axis=2) > threshold
    if m.sum() < 12 or m.all():
        raise ValueError(
            "No clear foreground. Supply an isolated object with alpha or mask."
        )
    y, x = np.where(m)
    return rgb, m, np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])


def normals(v, f):
    a, b, c = v[f.T]
    cross = np.cross(b - a, c - a)
    return unit(
        np.stack(
            [
                np.bincount(f.ravel(), np.repeat(d, 3), minlength=len(v))
                for d in cross.T
            ],
            1,
        )
    )


def rotation(angle):
    if isinstance(angle, str):
        return ROT[angle]
    a = np.deg2rad(angle)
    return np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
