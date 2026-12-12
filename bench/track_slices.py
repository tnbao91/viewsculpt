"""Audit occupancy and branch counts independently of the Euler characteristic."""

import csv
import sys
from itertools import groupby

import numpy as np
from body_probe import grid
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from track_cases import Mesh, dest, extra, root, shape


def count(v):
    return np.count_nonzero(np.bincount(nd.label(v)[0].ravel())[1:] > 12)


def sections(tag, w):
    old = dest if tag in extra else root.parent / "sweep/release"
    models = [
        shape(tag),
        Mesh.load(old / f"sweep-{tag}.glb"),
        Mesh.load(dest / f"tracks-{tag}.glb"),
    ]
    layers = [grid(m, 192, 0, 192) for m in models]
    gt = layers[0]
    colors = np.array(
        [[32, 39, 48], [52, 223, 237], [255, 104, 117], [220, 225, 231]], dtype="uint8"
    )
    canvas = Image.new("RGB", (1040, 3 * 258), "#202730")
    draw = ImageDraw.Draw(canvas)
    reference = np.array([count(row) for row in gt])
    for j, (name, v) in enumerate(
        zip(["Reference", "audit.5", "audit.6"], layers, strict=True)
    ):
        cnt = np.array([count(row) for row in v])
        print(
            tag,
            name,
            "incorrect slice counts",
            np.sum(cnt != reference),
            "missing/excess",
            np.sum(gt & ~v),
            np.sum(v & ~gt),
            flush=True,
        )
        if tag == "trio":
            print(
                [
                    (int(n), group[0], group[-1])
                    for n, c in groupby(range(len(cnt)), lambda i: cnt[i])
                    if (group := list(c)) and n
                ],
                flush=True,
            )
        for y in range(192):
            w.writerow(
                [
                    tag,
                    name,
                    y,
                    reference[y],
                    cnt[y],
                    (gt[y] & ~v[y]).sum(),
                    (v[y] & ~gt[y]).sum(),
                ]
            )
        for i, y in enumerate([40, 80, 110, 121]):
            mask = (2 * gt[y] + v[y])[31:161, 30:140].T[::-1]
            panel = Image.fromarray(colors[mask]).resize(
                (260, 220), Image.Resampling.NEAREST
            )
            canvas.paste(panel, (260 * i, 258 * j + 38))
            draw.text(
                (260 * i + 14, 258 * j + 8),
                f"{name}  /  row {y}",
                fill="white",
                font=ImageFont.load_default(size=17),
            )
    canvas.save(dest / f"{tag}-slices.png")


if __name__ == "__main__":
    with (dest / "slices.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow("case version row target actual missing excess".split())
        for tag in sys.argv[1:] or ["trio", "original", "turn", "side", "fork", *extra]:
            sections(tag, w)
