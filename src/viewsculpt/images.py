"""Orthographic views. World +X right, +Y up, +Z toward the front camera."""

from dataclasses import dataclass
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


@dataclass
class View:
    name: str
    rgb: np.ndarray
    mask: np.ndarray
    normal: np.ndarray | None = None
    depth: np.ndarray | None = None

    @property
    def R(self):
        return ROT[self.name]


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


def prepare(images, n, masks=None, aligned=False):
    if not isinstance(images, dict):
        images = {"front": images}
    if "front" not in images or set(images) - set(ROT):
        raise ValueError("Provide front and optional left/right/back/top/bottom views")
    if not aligned and set(images) & {"top", "bottom"}:
        raise ValueError("Top/bottom require aligned square canvases")
    masks = (
        {} if masks is None else masks if isinstance(masks, dict) else {"front": masks}
    )
    if set(masks) - set(images):
        raise ValueError("Mask without a corresponding input image")
    raw = {k: load(v, masks.get(k)) for k, v in images.items()}
    aspect = max(1, max((b[2] - b[0]) / (b[3] - b[1]) for _, _, b in raw.values()))
    result = []
    for key, (rgb, m, b) in raw.items():
        if aligned:
            if m.shape[0] != m.shape[1]:
                raise ValueError("Aligned views must be square")
            box = (0, 0, m.shape[1], m.shape[0])
        else:
            side = int(np.ceil((b[3] - b[1]) * aspect / 0.91))
            x, y = np.rint((b[:2] + b[2:] - side) / 2).astype(int)
            box = (x, y, x + side, y + side)
        im = Image.fromarray(np.dstack([rgb, m.astype("uint8") * 255])).crop(box)
        a = np.asarray(im.resize((n, n), Image.Resampling.LANCZOS))
        mask = a[:, :, 3] >= 128
        if mask.sum() < 12:
            raise ValueError("Foreground too small for the chosen resolution")
        result.append(View(key, a[:, :, :3].copy(), mask))
    return result
