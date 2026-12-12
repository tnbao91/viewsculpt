"""Overlay incorrect support counts on the corresponding reference sections."""

import csv

import numpy as np
from evidence61_sections import Mesh, section, slice_plane, target
from PIL import Image, ImageDraw, ImageFont

p = target / "test-horse-up"
rows = [
    r for r in csv.DictReader((p / "sections.csv").open()) if r["new"] != r["reference"]
]
ms = [Mesh.load(p / f"{k}.glb") for k in ["truth", "standard", "final"]]
c = Image.new("RGB", (512, 210 * len(rows) + 30), "#101b28")
d = ImageDraw.Draw(c)
font = ImageFont.load_default(size=16)
d.text((6, 6), "White = overlap      Pink = missing      Blue = extra", font=font)
for i, r in enumerate(rows):
    y = int(r["y"])
    masks = [section(m, 256, 255 - y) for m in ms]
    for m, mask in zip(ms, masks):
        assert np.array_equal(mask, slice_plane(m, 256, 255 - y))
    for j, k in enumerate(["old", "new"]):
        a = np.uint8(masks[0]) + 2 * np.uint8(masks[j + 1])
        tile = np.uint8(
            [[16, 27, 40], [255, 53, 103], [65, 191, 246], [240, 240, 240]]
        )[a]
        c.paste(Image.fromarray(tile[38:218]), (256 * j, 56 + i * 210))
        d.text(
            (256 * j + 6, 30 + i * 210),
            f"y={y}   .{60 + j}   {r[k]} vs {r['reference']} reference",
            font=font,
        )
c.save(target / "release/misses.png")
