"""Check the new shapes in oblique views against the frozen camera-space reference."""

import csv
import importlib.util
import sys

import numpy as np
from band_unseen import dst, model
from hidden_score import Mesh, distances, probes
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from transfer_review import names, samples

from viewsculpt import inner
from viewsculpt.images import View
from viewsculpt.mesh import render, rotation
from viewsculpt.metrics import score

spec = importlib.util.spec_from_file_location(
    "viewsculpt.audit32", dst.parents[1] / "sections/final/isolate/viewsculpt/inner.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

tags = sys.argv[1:] or ["cabinet", "planter", "tripod"]
rows = []
page = Image.new("RGB", (960, 930), "#111923")
draw = ImageDraw.Draw(page)
font = ImageFont.load_default(size=16)
for col, title in enumerate(["Target", "Audit.33", "Target", "Audit.33"]):
    draw.text((col * 240 + 8, 8), title, font=font, fill="white")
for row, tag in enumerate(tags):
    o = model(tag)
    b = Mesh.load(dst / f"{tag}.glb")
    p, s = probes(o, 8393, 80000)
    start = dst / f"{tag}-input.glb"
    if start.exists():
        m = Mesh.load(start)
        vs = [View(k, None, np.isfinite(o.render(k, 192)[0])) for k in names]

        def replay(module):
            try:
                return module.refine(m, vs)[0]
            except ValueError as exc:
                print(tag, module.__name__, exc)
                return m

        trial = replay(inner)
        np.testing.assert_array_equal(
            trial.vertices.astype("f"), b.vertices.astype("f")
        )
        np.testing.assert_array_equal(trial.faces, b.faces)
        a = replay(old)
        print(
            tag,
            "hidden before step / .32 / .33",
            *[distances(t, p[~s]).mean() for t in (m, a, b)],
        )
    else:
        print(tag, "no refinement", distances(b, p[~s]).mean())
    for (k, pair), (_, pair2) in zip(samples(o), samples(b), strict=True):
        rows.append(
            dict(
                tag=tag,
                view=k,
                group="input" if k in names else "novel",
                **score(pair, pair2),
            )
        )
    for view, tilt in enumerate([35, -35]):
        R = Rotation.from_euler("x", tilt, degrees=True).as_matrix() @ rotation(35)
        for col, mesh in enumerate([o, b]):
            d, n = render(mesh.vertices * 136, mesh.faces, R, 272)
            light = 60 + 190 * np.maximum(0, n @ np.array([-0.48, 0.53, 0.699]))
            rgb = np.where(
                np.isfinite(d)[:, :, None],
                light[:, :, None] * [0.93, 0.97, 1],
                [17, 25, 35],
            )
            tile = Image.fromarray(rgb.clip(0, 255).astype("uint8"))
            page.paste(
                tile.crop((16, 0, 256, 272)), (240 * (2 * view + col), 50 + row * 298)
            )
    draw.text((8, 32 + row * 298), tag.upper(), font=font, fill="#76e0cf")
    for k in ["input", "novel"]:
        print(
            tag,
            k,
            *[
                np.mean([r[key] for r in rows if r["tag"] == tag and r["group"] == k])
                for key in ["iou", "depth_mae", "normal_deg"]
            ],
        )
page.save(dst / "compare.png")
with (dst / "views.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
