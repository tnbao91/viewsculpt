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


def load(image):
    arr = _rgba(image)
    rgb = arr[:, :, :3].copy()
    if arr[:, :, 3].min() < 128:
        m = arr[:, :, 3] >= 128
    else:
        rim = np.vstack([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bg = np.median(rim, axis=0)
        deviation = np.linalg.norm(rim - bg, axis=1)
        threshold = max(12, np.percentile(deviation, 70) * 2.5)
        if threshold > 80:
            raise ValueError("Background is not uniform. Supply an image with alpha.")
        m = np.linalg.norm(rgb - bg, axis=2) > threshold
    if m.sum() < 12 or m.all():
        raise ValueError("No clear foreground. Supply an isolated object with alpha.")
    return rgb, m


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


def named_images(folder):
    images = {k: folder / f"{k}.png" for k in ROT if (folder / f"{k}.png").is_file()}
    if not images:
        raise ValueError(f"No named reference PNGs found in {folder}")
    return images


def load_views(images, size=192):
    inputs = {}
    for name, image in (images or {}).items():
        if name not in ROT:
            raise ValueError(f"Unknown view {name}")
        rgb, mask = load(image)
        if mask.shape[0] != mask.shape[1] or (inputs and len(mask) != size):
            raise ValueError("Reference images must be square and equally sized")
        size = len(mask)
        if not 16 <= size <= 2048:
            raise ValueError("Reference size must be between 16 and 2048")
        inputs[name] = (rgb, mask)
    return inputs, size
