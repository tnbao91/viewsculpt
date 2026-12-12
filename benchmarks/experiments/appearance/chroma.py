import csv
import json
import subprocess

import numpy as np
from pigment_cases import Mesh, images, out, photo, shape
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter

from viewsculpt.mesh import rotation

root = out.parent / "chroma"
dst = root / "release"
frames = root / "frames"
frames.mkdir(exist_ok=True)
cases = ["orb", "spot", "panel", "rib", "stripe"]
angles = ["front", "back", "left", "right", "top", 37, 65, 125, 155, -135, -45]
for tag in cases:
    m = Mesh.load(root / f"{tag}-legacy.glb")
    file = dst / f"{tag}.glb"
    m.save(file, unlit=True)
    n = Mesh.load(file)
    for a, b in zip(vars(m).values(), vars(n).values(), strict=True):
        np.testing.assert_array_equal(a, b)
(root / "manifest.json").write_text(
    json.dumps(dict(cases=cases, views={k: rotation(k).tolist() for k in angles}))
)
subprocess.run(["node", root / "browser/test.mjs"], check=True)
rows = []
for tag in cases:
    obj = shape(tag)
    chart = Image.new("RGB", (4 * 240, 5 * 268), "#182029")
    draw = ImageDraw.Draw(chart)
    for k in angles:
        z, g = obj.render(k, 192)
        target = np.asarray(images(obj, tag, [k])[k])[:, :, :3].astype(float)
        flat = np.clip(
            target
            * 180
            / np.maximum(1, np.asarray(photo(z, g))[:, :, :3].mean(2, keepdims=True)),
            0,
            255,
        )
        ref = np.isfinite(z)
        a, b, sharp = [
            np.asarray(Image.open(frames / f"{tag}-{mode}-{k}.png"))
            for mode in ["legacy", "new", "sharp"]
        ]
        assert np.array_equal(a[:, :, 3], b[:, :, 3])
        assert np.array_equal(a[:, :, 3], sharp[:, :, 3])
        visible = b[:, :, 3] > 127
        mask = binary_erosion(ref & visible, iterations=2)
        edge = mask & (
            (maximum_filter(flat[:, :, 0], 5) - minimum_filter(flat[:, :, 0], 5)) > 20
        )
        err = [np.abs(c[:, :, :3] - flat).mean(2) for c in [a, b, sharp]]
        row = dict(
            tag=tag,
            angle=k,
            split="input" if isinstance(k, str) else "novel",
            missing=int((ref & ~visible).sum()),
            extra=int((visible & ~ref).sum()),
            pixels=int(mask.sum()),
            edges=int(edge.sum()),
        )
        for name, e in zip(["legacy", "new", "sharp"], err):
            row[name] = round(float(e[mask].mean()), 4)
            row[name + "_edge"] = (
                round(float(e[edge].mean()), 4) if edge.any() else None
            )
        rows.append(row)
        if k in ["front", 37, 125, -45]:
            i = ["front", 37, 125, -45].index(k)
            heat = np.stack(
                [np.minimum(255, err[1] * 3), err[1] * 0.6, err[1] * 0.25], 2
            )
            heat[ref ^ visible] = [0, 230, 255]
            for j, (label, rgb, valid) in enumerate(
                [
                    ("Target", flat, ref),
                    ("Legacy / unlit probe", a[:, :, :3], visible),
                    ("GLB / unlit", b[:, :, :3], visible),
                    ("RGB error x3 / mask", heat, ref | visible),
                    ("Trial / sharpen", sharp[:, :, :3], visible),
                ]
            ):
                chart.paste(
                    Image.fromarray(
                        np.where(valid[:, :, None], rgb, [24, 32, 41]).astype("uint8")
                    ).resize((240, 240)),
                    (240 * i, 268 * j + 28),
                )
                draw.text(
                    (240 * i + 10, 268 * j + 7),
                    f"{label}   {k}",
                    font=ImageFont.load_default(size=15),
                )
    chart.save(dst / f"{tag}.png")
with open(dst / "views.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for group in cases + ["input", "novel", "all"]:
    data = [r for r in rows if group in [r["tag"], r["split"], "all"]]
    print(
        group,
        *[
            round(
                np.average(
                    [r[key + suffix] or 0 for r in data],
                    weights=[r[count] for r in data],
                ),
                2,
            )
            for suffix, count in [("", "pixels"), ("_edge", "edges")]
            for key in ["legacy", "new", "sharp"]
        ],
    )
