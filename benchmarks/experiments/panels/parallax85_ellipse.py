"""Ablation only. Inscribe an ellipse in contiguous horizontal hull slices."""

import runpy
import sys
from pathlib import Path

import numpy as np

import viewsculpt.volume as volume

original = volume.marching_cubes


def smooth(field, *args, **kwargs):
    if field.ndim == 3:
        x, z = np.indices(field.shape[::2])
        for y in range(1, field.shape[1] - 1):
            a = field[:, y, :]
            mask = a > 0
            if mask.sum() < 128:
                continue
            u, v = np.where(mask)
            w, h = np.ptp(u) + 1, np.ptp(v) + 1
            if min(w, h) < 10 or mask.sum() < 0.78 * w * h:
                continue
            if np.max(np.diff(np.unique(u))) > 1 or np.max(np.diff(np.unique(v))) > 1:
                continue
            r = np.hypot(
                (x - 0.5 * (u.min() + u.max())) / (w * 0.5),
                (z - 0.5 * (v.min() + v.max())) / (h * 0.5),
            )
            np.minimum(a, (1 - r) * 0.5 * min(w, h), out=a)
    return original(field, *args, **kwargs)


if __name__ == "__main__":
    volume.marching_cubes = smooth
    sys.argv[1:] = ["ellipse"]
    runpy.run_path(
        str(Path(__file__).with_name("parallax85_external.py")), run_name="__main__"
    )
