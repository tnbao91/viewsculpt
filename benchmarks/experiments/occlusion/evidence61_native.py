import csv

import numpy as np
from edge49_review import save
from evidence61_cases import root as out
from evidence61_fresh import images as fresh_images
from general57 import Mesh, names
from PIL import Image, ImageDraw, ImageFont
from trace59_blind import images as new_images
from trace59_run import paths as images
from trace60_unseen import images as unseen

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
    paths = (
        fresh_images
        if t.startswith("fresh-")
        else unseen
        if t.startswith("test-")
        else new_images
        if t.startswith("blind-")
        else images
    )(t)
    a, b = [Mesh.load(out / t / f"{k}.glb") for k in ["standard", "final"]]
    for j, k in enumerate(names):
        x, y = j * 256, 30 + i * 284
        ref = np.asarray(Image.open(paths[k]))[:, :, 3] > 127
        old, new = [np.isfinite(m.render(k, len(ref))[0]) ^ ref for m in (a, b)]
        assert new.sum() <= old.sum()
        arr = np.where(ref[:, :, None], [44, 63, 81], [16, 27, 40])
        arr[old & ~new] = [45, 218, 164]
        arr[old & new] = [255, 174, 60]
        arr[~old & new] = [255, 42, 88]
        canvas.paste(
            Image.fromarray(arr.astype("uint8")).resize(
                (256, 256), Image.Resampling.NEAREST
            ),
            (x, y),
        )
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
