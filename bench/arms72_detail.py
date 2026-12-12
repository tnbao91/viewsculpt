"""Measure the side projection of the high-X shaft after GLB roundtrip."""

import csv

import numpy as np
from arms72_data import Mesh, root
from PIL import Image, ImageDraw, ImageFont

p = root / "BoomBox-base"
cols = ["Reference", ".71", "Pilot", ".72"]
paths = [
    p / "truth.glb",
    p / "standard.glb",
    root.parent / "material71/BoomBox-base/extension.glb",
    p / "final.glb",
]
n = 576
out = Image.new("RGB", (4 * 300, 644), "#101b28")
draw = ImageDraw.Draw(out)
font = ImageFont.load_default(size=18)
rows = []
for i, (label, path) in enumerate(zip(cols, paths)):
    m = Mesh.load(path)
    z, g = m.render("right", n)
    x = z[:, ::-1] / 3 + 95.5
    y, d = np.indices(x.shape) / 3 - 1 / 3
    region = (y < 94) & (d < 119) & (d > 8) & (abs(d - (1.4 * y - 9)) < 12)
    mask = (x >= 165.5) & region
    if not i:
        truth = mask
    iou = (truth & mask).sum() / (truth | mask).sum()

    def overlap(selection):
        return (truth & mask & selection).sum() / ((truth | mask) & selection).sum()

    rows.append(
        dict(
            mesh=label,
            shaft_iou=iou,
            upper_iou=overlap(y < 72),
            mount_iou=overlap((y >= 72) & (y < 84) & (d >= 89) & (d < 104)),
            recall=(truth & mask).sum() / truth.sum(),
        )
    )
    print(rows[-1])
    draw.text((i * 300 + 10, 8), label, font=font)
    lum = 70 + 140 * np.clip(g @ [-0.66, 0.6, 0.46], 0, 1)
    rgb = np.where(
        np.isfinite(z[..., None]), lum[..., None] * [0.9, 0.95, 1], [16, 27, 40]
    )
    patch = (
        Image.fromarray(rgb.astype("uint8")).crop((216, 0, 576, 360)).resize((297, 297))
    )
    out.paste(patch, (300 * i, 36))
    overlay = np.full((*x.shape, 3), [16, 27, 40], np.uint8)
    overlay[truth] = [255, 86, 66]
    overlay[mask] = [55, 211, 230]
    overlay[truth & mask] = [227, 236, 248]
    out.paste(
        Image.fromarray(overlay[:, ::-1]).crop((216, 0, 576, 360)).resize((297, 297)),
        (300 * i, 332),
    )
    draw.text((300 * i + 10, 602), "ROI IoU %.1f%%" % (100 * iou), font=font)
out.save(root / "release/shaft.png")
with (root / "release/shaft.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
