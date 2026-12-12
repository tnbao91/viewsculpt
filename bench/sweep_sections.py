"""Measure occupancy at the junction independently of mesh validity."""

import numpy as np
from body_probe import grid
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from sweep_cases import out, root, truth

from viewsculpt import Mesh

images = [
    truth("original"),
    Mesh.load(root.parent / "occlusion/release/occlusion-cross.glb"),
    Mesh.load(out / "sweep-original.glb"),
]
grids = [grid(m, 192, 0, 192) for m in images]
gt = grids[0]
palette = np.array(
    [[32, 39, 48], [52, 223, 237], [255, 104, 117], [220, 225, 231]], dtype="uint8"
)
canvas = Image.new("RGB", (1008, 498), "#202730")
draw = ImageDraw.Draw(canvas)
for j, v in enumerate(grids[1:]):
    print(f"audit.{4 + j}")
    for label, s in [("whole", slice(None)), ("junction", slice(95, 127))]:
        print(label, "missing", np.sum(gt[s] & ~v[s]), "excess", np.sum(v[s] & ~gt[s]))
    for i, y in enumerate([105, 115, 118, 122]):
        match = 2 * gt[y] + v[y]
        mask = match[54:138, 62:132].T[::-1]
        pic = Image.fromarray(palette[mask]).resize(
            (252, 210), Image.Resampling.NEAREST
        )
        canvas.paste(pic, (252 * i, 249 * j + 39))
        draw.text(
            (252 * i + 16, 249 * j + 9),
            f"audit.{4 + j}   /   row {y}",
            font=ImageFont.load_default(size=16),
            fill="white",
        )
        print(y, "components", nd.label(gt[y])[1], nd.label(v[y])[1])
canvas.save(out / "sections.png")
