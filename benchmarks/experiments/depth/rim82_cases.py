"""Independent pocket depths, lights and flat painted controls."""

import json
import sys

import numpy as np
import solid80_cases as c
from PIL import Image
from rim82 import dst, measure, release, run

variants = {
    "Copper82": ((112, 72, 19, 5, 0, 31, 1), (0.60, 0.55), (2, 1), 6, 0.62),
    "Sand82": ((126, 65, 26, 7, 0, -20, 1), (0.57, 0.45), (-5, 0), 10, 0.48),
    "Mist82": ((119, 75, 30, 7, 0, 22, 1), (0.66, 0.58), (3, 3), 9, 0.83),
    "Ochre82": ((130, 67, 18, 5, 0, -28, 1), (0.64, 0.47), (0, 1), 5, 1),
    "Raised82": ((116, 71, 25, 6, 0, 25, 1), (0.55, 0.45), (0, 0), 6, 1),
    "Print82": ((117, 71, 22, 5, 0, 26, 1), (0.58, 0.5), (0, 0), 0, 1),
    "Border82": ((132, 68, 24, 6, 0, -19, 1), (0.56, 0.55), (0, 0), 0, 1),
    "Flat82": ((115, 68, 21, 6, 0, 21, 1), (0.61, 0.51), (0, 0), 0, 1),
}


def build(t):
    p, frac, offset, depth, light = variants[t]
    c.root = dst
    c.cases[t] = p
    c.build(
        t,
        kind=("Raised" if t.startswith("Raised") else "Inset") if depth else "plain",
        fractions=frac,
        offset=offset,
        depth=depth,
    )
    m = c.Mesh.load(dst / t / "truth.glb")
    scale = 1.68 * 96 / (p[1] + 59)
    for k, path in c.inputs(t).items():
        a = np.array(Image.open(path))
        z, n = m.render(k, 192)
        if t in ("Mist82", "Ochre82"):
            rgb = (0.29 + 0.71 * np.clip(n @ [0.61, 0.53, 0.53], 0, 1))[..., None] * [
                84,
                190,
                141,
            ]
            a[:, :, :3] = rgb.clip(0, 255).astype("uint8")
        a[:, :, :3] = (a[:, :, :3] * light).astype("uint8")
        if not depth and k in ("front", "left", "right"):
            from viewsculpt.images import ROT

            y, x = np.indices(z.shape)
            xyz = np.stack(
                [x - 95.5, 95.5 - y, np.where(np.isfinite(z), z, 0)], axis=-1
            )
            local = xyz @ ROT[k] @ c.rotation(p[5])
            local[:, :, 1] -= m.vertices[:, 1].max() * 96 - scale * p[1] / 2
            r = abs(local[:, :, :2]) / (np.array(p[:2]) * frac * scale / 2)
            inside = (r.max(2) < 1) & (local[:, :, 2] > 0) & np.isfinite(z)
            if t == "Print82":
                a[inside, :3] = [16, 28, 39]
            elif t == "Border82":
                a[inside & (r.max(2) > 0.82), :3] = [45, 36, 14]
            elif k == "front":
                a[inside, :3] = [155, 115, 51]
                a[inside & (r.max(2) > 0.86), :3] = [35, 26, 11]
        Image.fromarray(a).save(path)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        (release / "variants.json").write_text(
            json.dumps({t: measure(t, v[0][5]) for t, v in variants.items()}, indent=2)
        )
    else:
        for t in variants:
            if sys.argv[1] == "old":
                build(t)
            run(t, sys.argv[1])
