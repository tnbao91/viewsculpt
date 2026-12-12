"""Compare exported meshes using bottom, input, azimuthal and spherical cameras."""

import csv
import sys

import numpy as np
from body_build import verify
from fixtures import photo
from PIL import Image, ImageDraw, ImageFont
from transfer_review import names, samples
from transfer_stress import cameras, draw
from under_eval import bottom, cases, dest, inputs, truth

from viewsculpt import Mesh
from viewsculpt.metrics import score


def scores(m, gt):
    q = bottom(m, gt)
    z = gt.render("bottom", 192)[0]
    d = m.render("bottom", 192)[0]
    low = np.isfinite(d) & (z > z.max() - 13)
    dif = abs(z[low] - d[low])
    same = dif <= 10
    return dict(
        **q,
        median=float(np.median(dif)),
        big=int((~same).sum()),
        total=int(low.sum()),
        within10=float(dif[same].mean()),
    )


def views(m):
    for k, r in samples(m):
        yield ("input" if k in names else "novel"), k, r
    calc = draw(m)
    for yaw, pitch, R in cameras(24):
        yield (
            ("below" if pitch < 0 else "above"),
            str((round(yaw, 3), round(pitch, 3))),
            calc(R),
        )
    yield "bottom", "bottom", m.render("bottom", 192)


def line(data, path):
    with (dest / path).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def review(tags, label):
    rows = []
    sole = []
    board = Image.new("RGB", (4 * 280, len(tags) * 247), "#202730")
    pen = ImageDraw.Draw(board)
    for j, tag in enumerate(tags):
        if tag in cases:
            prior, _ = inputs(tag)
            gt = truth(tag)
        else:
            folder = dest / "holdout" / tag
            prior = Mesh.load(folder / "baseline/candidate.glb")
            gt = Mesh.load(folder / "truth.glb")
        path = dest / "verified" / tag / "feet.glb"
        out = Mesh.load(path) if path.exists() else prior
        if tag in cases and out is prior:
            raise ValueError(f"Missing output {tag}")
        euler = verify(prior, None)["euler"]
        verify(out, euler)
        for name, m in [("prior", prior), ("new", out)]:
            b = scores(m, gt)
            sole.append(dict(tag=tag, method=name, **b))
            print(
                tag,
                name,
                len(m.faces),
                *[
                    round(float(b[k]), 4)
                    for k in [
                        "base_z",
                        "median",
                        "big",
                        "within10",
                        "base_angle",
                        "bottom_z",
                        "bottom_angle",
                    ]
                ],
                flush=True,
            )
        for (kind, k, r), (_, _, a), (_, _, b) in zip(
            views(gt), views(prior), views(out), strict=True
        ):
            for method, o in [("prior", a), ("new", b)]:
                rows.append(
                    dict(asset=tag, method=method, group=kind, angle=k, **score(r, o))
                )
        for kind in ["input", "novel", "below", "above"]:
            group = [r for r in rows if r["asset"] == tag and r["group"] == kind]
            pairs = []
            for metric in ["iou", "depth_mae", "normal_deg"]:
                a, b = [np.array([r[metric] for r in group[i::2]]) for i in range(2)]
                pairs.append(
                    (
                        round(float(a.mean()), 5),
                        round(float(b.mean()), 5),
                        int(((b > a) if metric == "iou" else (b < a)).sum()),
                    )
                )
            print(tag, kind, pairs, flush=True)
        for i, (name, m) in enumerate(
            [("Target", gt), ("Prior", prior), ("New", out), ("Low angle", out)]
        ):
            x, y = i * 280, j * 247
            pen.text(
                (x + 8, y + 4), f"{tag} / {name}", font=ImageFont.load_default(size=16)
            )
            low = Mesh((m.vertices - [0, -0.72, 0.12]) * 1.96, m.faces)
            if i == 3:
                from viewsculpt.mesh import render, rotation

                p = np.deg2rad(-29.0)
                tilt = np.array(
                    [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
                )
                sample = render(
                    low.vertices * 140, low.faces, tilt @ rotation(-30), 280
                )
            else:
                sample = low.render("bottom", 280)
            layer = photo(*sample).crop((0, 30, 280, 250))
            board.paste(layer, (x, y + 26), layer)
    line(rows, label + ".csv")
    line(sole, label + "-bottom.csv")
    board.save(dest / (label + ".png"))


if __name__ == "__main__":
    review(sys.argv[2:] or cases, sys.argv[1])
