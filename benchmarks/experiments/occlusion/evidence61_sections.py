"""Check every separated cross-section in the lower half of each reference."""

import sys

import numpy as np
from edge49_review import save
from evidence61_cases import root as target
from general57 import Mesh
from limb58_slices import section as slice_plane
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd


def section(mesh, n, row):
    # Cache triangle extents to avoid transforming a full mesh on every cut.
    if not hasattr(mesh, "limits"):
        y = mesh.vertices[:, 1] * n / 2 + (n - 1) / 2
        heights = y[mesh.faces]
        mesh.limits = heights.min(1), heights.max(1)
    low, high = mesh.limits
    level = n - 1 - row + 0.0001
    active = (low < level) & (high >= level)
    return slice_plane(Mesh(mesh.vertices, mesh.faces[active]), n, row)


def count(mask):
    components = nd.label(mask, np.ones((3, 3)))[0]
    return int((np.bincount(components.ravel())[1:] > 5).sum())


def check(t):
    p = target / t
    ms = [Mesh.load(p / f"{k}.glb") for k in ["truth", "standard", "final"]]
    rows = []
    for y in range(128):
        ref = section(ms[0], 256, 255 - y)
        n = count(ref)
        if n < 3:
            continue
        row = dict(y=y, reference=n)
        for k, m in zip(["old", "new"], ms[1:]):
            mask = section(m, 256, 255 - y)
            row[k] = count(mask)
            row[k + "_iou"] = (ref & mask).sum() / (ref | mask).sum()
            row[k + "_missed"] = (ref & ~mask).sum()
            row[k + "_extra"] = (mask & ~ref).sum()
        rows.append(row)
    if not rows:
        print(t, "no rows")
        return
    save(p / "sections.csv", rows)
    print(
        t,
        len(rows),
        [
            (
                k,
                sum(r["reference"] == r[k] for r in rows),
                round(float(np.mean([r[k + "_iou"] for r in rows])), 4),
                sum(int(r[k + "_missed"]) for r in rows),
                sum(int(r[k + "_extra"]) for r in rows),
            )
            for k in ["old", "new"]
        ],
        flush=True,
    )
    canvas = Image.new("RGB", (768, 3 * 288), "#101b28")
    d = ImageDraw.Draw(canvas)
    f = ImageFont.load_default(size=16)
    for i, idx in enumerate([len(rows) // 4, len(rows) // 2, len(rows) * 3 // 4]):
        y = rows[idx]["y"]
        for j, m in enumerate(ms):
            mask = section(m, 256, 255 - y)
            canvas.paste(
                Image.fromarray(
                    np.where(mask[:, :, None], [126, 230, 208], [16, 27, 40]).astype(
                        "uint8"
                    )
                ),
                (256 * j, 288 * i + 28),
            )
            d.text(
                (256 * j + 6, i * 288 + 5),
                f"{[t + ' y=' + str(y), '.60', '.61'][j]}   {count(mask)}",
                font=f,
            )
    canvas.save(p / "sections.png")


if __name__ == "__main__":
    for t in sys.argv[1:]:
        check(t)
