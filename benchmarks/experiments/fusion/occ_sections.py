"""Compare horizontal occupancy of exported surfaces against the evaluation mesh."""

import numpy as np
from body_probe import grid
from PIL import Image, ImageDraw, ImageFont
from topo_probe import Mesh, dest, root

out = dest.parent / "occlusion" / "release"
colors = np.array(
    [[32, 39, 48], [52, 223, 237], [255, 104, 117], [220, 225, 231]], dtype=np.uint8
)
for tag in ["bunny", "closed"]:
    p = root / tag
    gt, a, b = [
        grid(Mesh.load(k), 192, 0, 60)
        for k in [
            p / "reference.glb",
            dest / "release" / (tag + ".glb"),
            out / (tag + ".glb"),
        ]
    ]
    canvas = Image.new("RGB", (840, 552), "#202730")
    draw = ImageDraw.Draw(canvas)
    for j, (v, label) in enumerate([(a, "audit.3"), (b, "audit.4")]):
        print(tag, label, "miss/excess", np.sum(gt & ~v), np.sum(v & ~gt))
        for i, y in enumerate([29, 39, 49]):
            mask = gt[y, 20:160, 20:140] * 2 + v[y, 20:160, 20:140]
            pic = Image.fromarray(colors[mask.T[::-1]]).resize(
                (280, 240), Image.Resampling.NEAREST
            )
            canvas.paste(pic, (280 * i, 276 * j + 36))
            draw.text(
                (280 * i + 20, 276 * j + 10),
                f"{label}   /   row {y}",
                fill="white",
                font=ImageFont.load_default(size=17),
            )
    canvas.save(out / (tag + "-sections.png"))
