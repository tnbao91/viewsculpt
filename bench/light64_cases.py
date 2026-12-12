"""Independent poses and surface finishes plus two-support controls."""

import runpy
import sys
from pathlib import Path

import axis62_holdout as solids
import cues63_cases as prior
import edge49_case
import numpy as np
from general57 import Mesh, names
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

root = Path("audit/light64")
known = prior.known + list(prior.cases)
cases = {
    "hold-soft": (38, 49, 6, 4, 1, 0.41),
    "hold-soft-reflected": (38, 49, 6, 4, 1, 0.41),
    "hold-noisy": (35, 47, 6, 4, 0, -0.18),
    "hold-noisy-reflected": (35, 47, 6, 4, 0, -0.18),
    "hold-grain": (37, 54, 7, 4, 0, -0.57),
    "hold-grain-reflected": (37, 54, 7, 4, 0, -0.57),
    "hold-ring": (39, 55, 6, 4, 0, 0.56),
    "hold-ring-reflected": (39, 55, 6, 4, 0, 0.56),
    "hold-twin": (45, 52, 10, 2, 0, 0.35),
    "hold-striped": (45, 52, 10, 2, 0, -0.45),
    "hold-bunny": (23, 0, 0, 0, 0, -0.3),
    "hold-cow": (-28, 0, 0, 0, 0, 0.4),
}


def images(t):
    return (
        {k: root / t / (k + ".png") for k in names} if t in cases else prior.images(t)
    )


if __name__ == "__main__":
    rng = np.random.default_rng(264)
    for t, (yaw, r, w, k, blur, lx) in cases.items():
        if k:
            solids.cases[t] = (k, yaw, 0, r, r, w, 0.0)
            m = solids.make(t)
            if t.endswith("reflected"):
                m = Mesh(m.vertices * [-1, 1, 1], m.faces[:, ::-1].copy())
        else:
            base = Mesh.load(prior.root / "cases" / t[5:] / "truth.glb")
            v = Rotation.from_euler("yx", [yaw, 9], degrees=True).apply(base.vertices)
            m = Mesh(
                (v - (v.max(0) + v.min(0)) / 2) * 1.6 / np.ptp(v, axis=0).max(),
                base.faces,
            )
        d = root / t
        d.mkdir(exist_ok=True)
        m.save(d / "truth.glb")
        for name, p in images(t).items():
            z, n = m.render(name, 192)
            g = 52 + 166 * np.clip(n @ [lx, 0.53, 0.68], 0, 1) + 23 * n[:, :, 2]
            if blur:
                g = gaussian_filter(np.where(np.isfinite(z), g, 230.0), blur)
            i, j = np.indices(z.shape)
            if "noisy" in t:
                g += rng.normal(0, 6, g.shape)
            if "grain" in t:
                g *= 1 + 0.20 * np.sin(0.55 * j + 0.12 * i + 0.5 * np.cos(i * 0.19))
            if "striped" in t:
                g *= np.where(j % 13 < 6, 0.45, 1.0)
            rgb = np.clip(g[:, :, None] * [0.86, 1.0, 0.94], 0, 255)
            Image.fromarray(
                np.dstack([rgb, 255 * np.isfinite(z)]).astype("uint8")
            ).save(p)
    edge49_case.images = images
    sys.argv[1:] = list(cases)
    runpy.run_module("edge49_batch", run_name="__main__")
