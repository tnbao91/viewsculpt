"""Horizontal section through each recessed panel, same units for all meshes."""

import numpy as np
from fillet53_run import dst
from fillet53_run import truth as model
from PIL import Image, ImageDraw, ImageFont

from viewsculpt import Mesh

im = Image.new("RGB", (1920, 1370), "#0d1722")
draw = ImageDraw.Draw(im)
font = ImageFont.load_default(size=33)
colors = ["#53e3cc", "#ff9e67", "#beabff"]
for j, label in enumerate(["Target", "Audit.52", "Audit.53"]):
    draw.text((515 + j * 389, 16), label, font=font, fill=colors[j])
for i, (t, row, center, z0) in enumerate(
    [("loft", 89, 76, 16), ("angle-short", 89, 93, 16), ("bin", 88, 75, 8)]
):
    y = 76 + i * 427
    meshes = [model(t), Mesh.load(dst / f"{t}-before.glb"), Mesh.load(dst / f"{t}.glb")]
    img = Image.open(dst / f"{t}.webp").crop((0, 0, 192, 192)).resize((384, 384))
    im.paste(img, (0, y))
    draw.line((0, y + row * 2, 384, y + row * 2), fill="white", width=2)
    draw.text((15, y + 8), t.upper(), font=font)
    for j in [-10, -5, 0, 5, 10]:
        yy = y + 218 - 10 * j
        draw.line((489, yy, 1890, yy), fill="#354458", width=2)
        draw.text((416, yy - 18), str(j + z0), font=font)
    draw.line(
        (490 + (center - 20) * 9, y + 50, 490 + (center - 20) * 9, y + 385),
        fill="#607892",
        width=2,
    )
    for k, m in enumerate(meshes):
        z = m.render("front", 192)[0][row]
        xs = np.where(
            np.isfinite(z) & (np.arange(len(z)) >= 20) & (np.arange(len(z)) < 175)
        )[0]
        draw.text(
            (515 + k * 389, y + 5), f"{z[center]:.2f} px", font=font, fill=colors[k]
        )
        draw.line(
            [(490 + 9 * (int(x) - 20), y + 218 - 10 * (z[x] - z0)) for x in xs],
            fill=colors[k],
            width=[6, 10, 4][k],
        )
        print(t, k, z[center])
im.resize((960, 685), Image.Resampling.LANCZOS).save(dst / "profiles.png")
