"""Rebuild texture controls with the revised package and compare to .64."""

import csv

import numpy as np
from cross65_cases import root
from light64_materials import Mesh, dst, edge49_batch, images, objects, tags
from PIL import Image, ImageDraw, ImageFont

import viewsculpt

out = root / "materials"
out.mkdir(exist_ok=True)
edge49_batch.install()
print(viewsculpt.__file__, flush=True)
for t in tags:
    r = viewsculpt.reconstruct(images(t), size=192, aligned=True)
    p = out / (t + ".glb")
    r.save(p)
    assert p.read_bytes() == (dst / t / "final.glb").read_bytes(), t
    print(t, "matched", flush=True)
n = 224
canvas = Image.new("RGB", (5 * n, 2 * (n + 30) + 38), "#101b28")
draw = ImageDraw.Draw(canvas)
font = ImageFont.load_default(size=16)
for j, label in enumerate(
    [
        "Plain input",
        "Base color input",
        "Reference 37°",
        "From plain",
        "From base color",
    ]
):
    draw.text((j * n + 8, 8), label, font=font)
for i, k in enumerate(objects):
    y = 38 + i * (n + 30)
    for j, style in enumerate(["plain", "base"]):
        t = k + "-" + style
        im = Image.open(images(t)["front"]).resize((n, n))
        canvas.paste(im, (j * n, y), im.getchannel("A"))
        row = next(csv.DictReader((dst / t / "final-score.csv").open()))
        draw.text(
            ((3 + j) * n + 8, y + n),
            f"MAE  {float(row['novel_depth_mae']):.3f} px",
            font=font,
        )
    for j, file in enumerate(
        [
            dst / (k + "-plain") / "truth.glb",
            out / (k + "-plain.glb"),
            out / (k + "-base.glb"),
        ]
    ):
        z, normals = Mesh.load(file).render(37, n)
        g = (
            50
            + 172 * np.maximum(0, normals @ [-0.63, 0.48, 0.61])
            + 24 * np.clip(normals[:, :, 2], 0, 1)
        )
        rgb = np.where(
            np.isfinite(z)[:, :, None], g[:, :, None] * [0.94, 0.98, 1], [16, 27, 40]
        )
        canvas.paste(
            Image.fromarray(rgb.clip(0, 255).astype("uint8")), ((j + 2) * n, y)
        )
    draw.text((6, y + n), k + "  /  Khronos glTF Sample Assets", font=font)
canvas.save(root / "release/materials.png")
