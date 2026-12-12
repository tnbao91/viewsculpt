"""Limit filtering to bands with similar neighboring spans."""

import runpy
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from viewsculpt import elliptic

original = elliptic.round_slices


def local(field):
    occupied = field > 0
    spans = np.stack((occupied.any(0).sum(1), occupied.any(2).sum(0)), axis=1)
    count = original(field)
    if count:
        keep = (spans.min(1) > 10) & (
            np.abs(np.diff(spans, axis=0, prepend=spans[:1])).max(1) <= 3
        )
        weight = nd.gaussian_filter1d(
            nd.binary_erosion(keep, iterations=2).astype("f"), 0.8
        )
        for i in range(0, len(field), 16):
            block = field[i : i + 16]
            filtered = nd.gaussian_filter1d(np.clip(block, -3, 3), 1.6, axis=1)
            block += weight[None, :, None] * (filtered - block)
    return count


if __name__ == "__main__":
    elliptic.round_slices = local
    runpy.run_path(
        str(Path(__file__).with_name("parallax85_external.py")), run_name="__main__"
    )
