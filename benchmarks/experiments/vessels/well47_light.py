"""Isolate the final fit under changed illumination with fixed input geometry."""

import csv

import numpy as np
from PIL import Image
from transfer_review import names
from well47_case import Mesh, baseline, dst, model

from viewsculpt import well
from viewsculpt.images import prepare

rows = []
for t in ["mug", "slim", "low", "solid"]:
    m = Mesh.load(baseline(t))
    gt = model(t)
    truth = {name: gt.render(name, 192) for name in names}
    for azimuth in (0, 38, 84, 141, 195, 268):
        angle = np.deg2rad(azimuth)
        light = np.array([0.76 * np.cos(angle), 0.76 * np.sin(angle), 0.65])
        images = {}
        for k, (z, n) in truth.items():
            g = 80 + 121 * np.maximum(n @ light, 0) + 16 * n[:, :, 2]
            images[k] = Image.fromarray(
                np.dstack([g, g, g, np.isfinite(z) * 255]).astype("uint8")
            )
        for paint in [False, True] if t == "solid" else [False]:
            if paint:
                rgb = np.array(images["top"])
                y, x = np.indices((192, 192))
                rgb[abs(np.hypot(x - 92.13, y - 100.64) - 35.55) < 1.5, :3] = 60
                images["top"] = Image.fromarray(rgb)
            try:
                b, info = well.refine(m, prepare(images, 192, aligned=True))
                status = "accepted"
                assert t != "solid"
                error = abs(b.render("top", 192)[0][96, 96] - truth["top"][0][96, 96])
            except ValueError as exc:
                status = str(exc)
                error = None
            rows.append(
                dict(tag=t, paint=paint, azimuth=azimuth, status=status, error=error)
            )
            print(t, paint, azimuth, status, error, flush=True)
with (dst / "light.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
