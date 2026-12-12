"""Input preparation for historical reconstruction experiments."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..views import ROT, load
from ..views import _rgba as _rgba
from ..views import unit as unit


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
