"""Render candidate ambiguity alongside the frozen package results."""

import csv

import numpy as np
from axis62_run import root
from general57 import Mesh
from PIL import Image, ImageDraw, ImageFont

n = 236
im = Image.new("RGB", (n * 4, 4 * (n + 28) + 42), "#101b28")
d = ImageDraw.Draw(im)
f = ImageFont.load_default(size=16)
for i, title in enumerate(
    ["Reference", ".62 selected", "Alternative A", "Alternative B"]
):
    d.text((i * n + 8, 8), title, font=f)
for i, (t, angle) in enumerate(
    [
        ("check-five", 37),
        ("check-lean", 37),
        ("check-flat", "front"),
        ("check-flat", 37),
    ]
):
    for j, k in enumerate(
        ["truth", "final", "left" if t == "check-flat" else "final", "right"]
    ):
        if j == 3 and t != "check-flat":
            continue
        p = (root if j < 2 else root / "research") / t
        m = Mesh.load(p / (k + ".glb"))
        z, v = m.render(angle, n)
        g = (
            50
            + 170 * np.maximum(0, v @ [-0.63, 0.48, 0.61])
            + 24 * np.clip(v[:, :, 2], 0, 1)
        )
        rgb = np.where(
            np.isfinite(z)[:, :, None], g[:, :, None] * [0.94, 0.98, 1], [16, 27, 40]
        )
        y = 42 + i * (n + 28)
        im.paste(Image.fromarray(rgb.clip(0, 255).astype("uint8")), (j * n, y))
        if j:
            r = next(csv.DictReader((p / (k + "-score.csv")).open()))
            title = (
                "5 masks  " + str(int(5 * float(r["input_xor"]))) + " px"
                if angle == "front"
                else f"12 views  {float(r['novel_depth_mae']):.2f} px"
            )
        else:
            title = t + "  " + str(angle)
        d.text(
            (j * n + 8, y + n), title, font=f, fill="#68dfbc" if not j else "#f3bd90"
        )
im.save(root / "release/alternatives.png")
