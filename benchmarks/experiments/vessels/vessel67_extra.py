"""Fresh illumination, faceted shading and independent inner slopes."""

import runpy
import sys

import numpy as np
from PIL import Image
from vessel67_cases import build, edge49_case, images

extra = {
    "mist": (150, 26, 38, 5, 61, 72, (0.6, -0.5, 0.53)),
    "matte": (130, 23, 36, 6, 120, 112, (-0.46, -0.4, 0.76)),
    "flat-cone": (140, 21, 37, 4, 100, 96, (0.54, 0.48, 0.59)),
    "flat-bowl": (140, 21, 37, 4, 32, 96, (0.54, 0.48, 0.59)),
    "flat-ink": (140, 21, 37, 4, 0, 96, (0.54, 0.48, 0.59)),
    "steep": (132, 19, 40, 5, 108, 104, (0.3, 0.4, 0.85)),
}
if __name__ == "__main__":
    rng = np.random.default_rng(7518)
    for t, p in extra.items():
        build(t, p)
        for k, path in images(t).items():
            a = np.array(Image.open(path))
            if t == "mist":
                a[:, :, :3] = np.clip(
                    a[:, :, :3] + rng.normal(0, 2, a[:, :, :3].shape), 0, 255
                )
            if t == "flat-ink" and k == "top":
                x = np.arange(192) - 95.5
                rho = np.hypot(x[:, None], x)
                a[(rho > 20) & (rho < 33), :3] = [25, 32, 34]
            Image.fromarray(a).save(path)
    edge49_case.images = images
    sys.argv[1:] = extra.keys()
    runpy.run_module("edge49_batch", run_name="__main__")
