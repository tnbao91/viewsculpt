"""Independent transfer set, novel camera depth residuals in pixel units."""

import csv

import numpy as np
from depth55 import root
from PIL import Image, ImageDraw, ImageFont

from viewsculpt import Mesh

p = root / "55223"
rows = list(csv.DictReader((p / "scores.csv").open()))
n = 236
im = Image.new("RGB", (4 * n, 4 * n + 40), "#101925")
d = ImageDraw.Draw(im)
f = ImageFont.load_default(size=18)
for j, t in enumerate(["Front input", "Reference", "Shadow trial", "Depth error"]):
    d.text(
        (j * n + 10, 8), t, font=f, fill=["white", "#57ddc8", "#c5afff", "#ffb277"][j]
    )
for i, k in enumerate([1, 32, 39, 9]):
    y = 40 + n * i
    src = Image.open(p / f"{k}.png").resize((n, n))
    im.paste(src, (0, y), src.getchannel("A"))
    d.text((6, y), f"#{k}", font=f)
    for j, path in enumerate([p / f"{k}-ref.glb", p / f"{k}.glb"]):
        if j and rows[k]["status"] != "accepted":
            d.text((n * 2 + 8, y + 75), "Rejected", font=f, fill="#ffa485")
            d.text((n * 2 + 8, y + 103), rows[k]["status"], font=f)
            continue
        m = Mesh.load(path)
        vertices = m.vertices[m.faces].reshape(-1, 3)
        faceted = Mesh(vertices, np.arange(len(vertices)).reshape(-1, 3))
        z, v = faceted.render(44, n)
        g = 49 + 196 * np.maximum(0, v @ [-0.57, 0.62, 0.54])
        rgb = np.where(
            np.isfinite(z)[:, :, None], g[:, :, None] * [0.92, 0.98, 1], [16, 25, 37]
        )
        im.paste(Image.fromarray(rgb.astype("uint8")), ((j + 1) * n, y))
        if not j:
            ref = z
            continue
        mask = np.isfinite(z) & np.isfinite(ref)
        diff = np.zeros_like(z)
        diff[mask] = abs(z[mask] - ref[mask]) * 192 / n
        rgb = np.where(
            mask[:, :, None],
            [37, 55, 75] + np.minimum(diff[:, :, None] / 3, 1) * [218, 107, -44],
            [16, 25, 37],
        )
        rgb[np.isfinite(z) ^ np.isfinite(ref)] = [255, 56, 107]
        im.paste(Image.fromarray(rgb.astype("uint8")), (3 * n, y))
        d.text(
            (n * 3 + 5, y + n - 25),
            f"12 views   {float(rows[k]['novel']):.3f} px",
            font=f,
        )
im.save(root / "transfer.png")
