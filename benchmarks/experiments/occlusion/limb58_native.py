"""Inspect reopened exports on the original 256px grid."""

import csv

import numpy as np
from edge49_review import save
from general57 import Mesh, names
from limb58_holdout import images as new_images
from limb58_run import images, out
from limb58_slices import section
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

dst = out / "release"
changes = [
    r["tag"]
    for r in csv.DictReader((dst / "summary.csv").open())
    if r["old_novel_depth_mae"] != r["novel_depth_mae"]
]
canvas = Image.new("RGB", (256 * 5, len(changes) * 284 + 30), "#101b28")
draw = ImageDraw.Draw(canvas)
font = ImageFont.load_default(size=17)
data = []
for i, t in enumerate(changes):
    paths = (new_images if t.startswith("new-") else images)(t)
    a, b = [Mesh.load(out / t / f"{k}.glb") for k in ["standard", "final"]]
    for j, k in enumerate(names):
        x, y = j * 256, 30 + i * 284
        ref = np.asarray(Image.open(paths[k]))[:, :, 3] > 127
        old, new = [np.isfinite(m.render(k, 256)[0]) ^ ref for m in (a, b)]
        assert new.sum() <= old.sum()
        arr = np.where(ref[:, :, None], [44, 63, 81], [16, 27, 40])
        arr[old & ~new] = [45, 218, 164]
        arr[old & new] = [255, 174, 60]
        arr[~old & new] = [255, 42, 88]
        canvas.paste(Image.fromarray(arr.astype("uint8")), (x, y))
        draw.text((x + 5, 5), k, font=font)
        draw.text(
            (x + 5, y + 256),
            f"{t if not j else ''}  {old.sum()} → {new.sum()}",
            font=font,
        )
        data.append(
            dict(
                tag=t,
                view=k,
                before=old.sum(),
                after=new.sum(),
                fixed=(old & ~new).sum(),
                introduced=(~old & new).sum(),
            )
        )
save(dst / "native.csv", data)
canvas.save(dst / "native.png")
slices = Image.new("RGB", (256 * 3, 284 * 4), "#101b28")
d = ImageDraw.Draw(slices)
for i, (t, r) in enumerate(
    [("chair-256", 163), ("horse-up-256", 148), ("new-table", 158), ("new-stool", 164)]
):
    for j, k in enumerate(["truth", "standard", "final"]):
        mask = section(Mesh.load(out / t / f"{k}.glb"), 256, r)
        components = nd.label(mask, np.ones((3, 3)))[0]
        count = int((np.bincount(components.ravel())[1:] > 5).sum())
        slices.paste(
            Image.fromarray(
                np.where(mask[:, :, None], [126, 230, 208], [16, 27, 40]).astype(
                    "uint8"
                )
            ),
            (256 * j, i * 284 + 25),
        )
        d.text((256 * j + 4, i * 284), f"{[t, '.57', '.58'][j]}   {count}", font=font)
slices.save(dst / "sections.png")
