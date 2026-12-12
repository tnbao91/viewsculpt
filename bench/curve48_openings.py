"""Render the handle in profile, alongside signed silhouette errors."""

import numpy as np
from curve48_case import dst, setup
from curve48_maps import load
from PIL import Image, ImageDraw, ImageFont

from viewsculpt.mesh import render, rotation

size = 320
im = Image.new("RGB", (size * 3, 4 * size + 56), "#101923")
draw = ImageDraw.Draw(im)
font = ImageFont.load_default(size=21)
for j, name in enumerate(["Target", "Audit.47", "Audit.48"]):
    draw.text((size * j + 14, 16), name, font=font)
for i, t in enumerate(["wave", "twist", "reverse", "tab"]):
    cx, cz, a, r, h, b, w = setup(t)
    mid = r + 0.37 * b
    center = np.array(
        [cx + mid * np.cos(np.radians(a)), h, cz + mid * np.sin(np.radians(a))]
    )
    scale = size / (2.72 * (b + w))
    for j, (m, N) in enumerate(load(t)):
        z, p = render((m.vertices - center) * scale, m.faces, rotation(-a), size, N)
        shade = 55 + 190 * np.maximum(0, p @ [-0.52, 0.52, 0.68])
        rgb = np.where(
            np.isfinite(z[:, :, None]),
            shade[:, :, None] * [0.92, 0.98, 1],
            [16, 25, 35],
        )
        y = 56 + size * i
        im.paste(Image.fromarray(rgb.astype("uint8")), (size * j, y))
    draw.rectangle((0, y, 119, y + 28), fill="#101923")
    draw.text((9, y), t.upper(), fill="#7ae1ce", font=font)
    draw.line((0, y - 1, 3 * size, y - 1), fill="#3c5368")
im.save(dst / "openings.png")
