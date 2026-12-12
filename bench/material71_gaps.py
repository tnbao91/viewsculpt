"""Foreground missing beyond two pixels, independent of aggregate IoU."""

import csv

import numpy as np
from material71_blind import blind
from material71_cases import Mesh, names, root, tags
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

rows = []
sheet = Image.new("RGB", (192 * 5, 216 * 4), "#101b28")
draw = ImageDraw.Draw(sheet)
for t in [*tags[::2], *blind]:
    d = root / t
    if not (d / "final.glb").exists():
        continue
    ref = Mesh.load(d / "truth.glb")
    for mode in ("standard", "final"):
        obj = Mesh.load(d / (mode + ".glb"))
        for i, k in enumerate(names):
            a = np.isfinite(ref.render(k, 192)[0])
            b = np.isfinite(obj.render(k, 192)[0])
            miss = a * distance_transform_edt(~b)
            excess = b * distance_transform_edt(~a)
            rows.append(
                dict(
                    tag=t,
                    mode=mode,
                    view=k,
                    max_gap=miss.max(),
                    missing_gt2=(miss > 2).sum(),
                    extra_gt2=(excess > 2).sum(),
                )
            )
            if t in ("BoomBox-base", "Lantern-base"):
                y = 216 * (2 * int(t == "Lantern-base") + int(mode == "final"))
                draw.text(
                    (192 * i + 8, y + 5),
                    k
                    + "   "
                    + (".71" if mode == "final" else ".70")
                    + "   gap %.1f px" % miss.max(),
                )
                im = np.full((192, 192, 3), [16, 27, 40], np.uint8)
                im[a & b] = [165, 185, 203]
                im[miss > 0] = [255, 68, 66]
                im[excess > 0] = [48, 241, 179]
                sheet.paste(Image.fromarray(im), (192 * i, y + 23))
        print(
            t,
            mode,
            max(r["max_gap"] for r in rows[-5:]),
            sum(r["missing_gt2"] for r in rows[-5:]),
        )
sheet.save(root / "release/gaps.png")
with (root / "release/gaps.csv").open("w") as out:
    w = csv.DictWriter(out, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
