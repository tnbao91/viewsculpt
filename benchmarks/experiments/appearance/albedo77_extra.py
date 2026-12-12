import sys

import numpy as np
from albedo77 import c, root, viewsculpt
from albedo77_refs import render
from PIL import Image

extra = {
    "WaterBottle-base": "WaterBottle-base",
    "Down": "Avocado-base",
    "World": "BarramundiFish-base",
    "Unlit": "Corset-base",
    "Dual": "BoomBox-base",
    "Soft": "SciFiHelmet-base",
}


def build():
    bottle = root.parent / "light64/materials"
    render("WaterBottle", folder=bottle, label="WaterBottle")
    for name, orig in extra.items():
        p = root / name
        p.mkdir(exist_ok=True)
        for k in c.names:
            ref = np.load(root / orig / (k + ".npz"))
            rgb, N, z = ref["rgb"], ref["N"], ref["z"]
            if name == "WaterBottle-base":
                (p / (k + ".png")).write_bytes(
                    (bottle / name / (k + ".png")).read_bytes()
                )
                continue

            def dot(v):
                return np.maximum(0, N @ v)

            if name == "Down":
                gain = 0.43 + 0.57 * dot([0.28, -0.74, 0.61])
            if name == "Soft":
                gain = 0.62 + 0.38 * dot([-0.4, -0.3, 0.866])
            if name == "World":
                gain = 0.32 + 0.68 * dot(c.rotation(k) @ [0.56, 0.55, 0.62])
            if name == "Unlit":
                gain = np.ones_like(z)
            if name == "Dual":
                gain = (
                    0.2 + 0.6 * dot([-0.8, 0.36, 0.47]) + 0.2 * dot([0.9, 0.13, 0.41])
                )
            Image.fromarray(
                np.dstack([rgb * gain[..., None], np.isfinite(z) * 255])
                .clip(0, 255)
                .astype("uint8")
            ).save(p / (k + ".png"))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        mode = sys.argv[1]
        for t in extra:
            p = root / t
            r = viewsculpt.reconstruct(
                {k: p / (k + ".png") for k in c.names},
                size=192,
                aligned=True,
                check_surface=True,
                model=None,
                color=True,
                **({"estimate_albedo": True} if mode == "revised" else {}),
            )
            r.save(p / (mode + ".glb"), unlit=mode == "standard")
            print(t, r.report.get("albedo"), flush=True)
