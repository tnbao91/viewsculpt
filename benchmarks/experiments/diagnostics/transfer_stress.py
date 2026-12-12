"""An independent angular sweep including undersides, after the CLI was frozen."""

import csv

import numpy as np
from fixtures import OUT, photo
from PIL import Image, ImageDraw, ImageFont
from transfer_shapes import dest, tags

from viewsculpt import Mesh
from viewsculpt.mesh import normals, render, rotation
from viewsculpt.metrics import score


def cameras(n):
    for i in range(n):
        y = ((i + 0.42) * 137.507764) % 360 - 180
        p = np.arcsin((i + 0.5) * 2 / n - 1)
        tilt = np.array(
            [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
        )
        yield y, np.rad2deg(p), tilt @ rotation(y)


def draw(m):
    v = m.vertices * 192
    n = normals(v, m.faces)
    return lambda R: render(v, m.faces, R, 384, n)


def run():
    rows = []
    cases = (*tags, "robot", "otter")
    board = Image.new("RGB", (384 * 4, 414 * len(cases)), "#202730")
    pen = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=19)
    for j, tag in enumerate(cases):
        real = tag == "otter"
        gt = Mesh.load((OUT if real else dest) / tag / "truth.glb")
        prior = Mesh.load(
            dest.parent / "body/verified/body.glb"
            if real
            else dest / tag / "library.glb"
        )
        cli = Mesh.load(
            dest / "verified" / ("otter-exposure" if real else tag) / "candidate.glb"
        )
        methods = [draw(m) for m in (gt, prior, cli)]
        worst = -1
        for yaw, pitch, R in cameras(24):
            reference, old, new = [fn(R) for fn in methods]
            stats = [score(reference, out) for out in (old, new)]
            for name, row in zip(["baseline", "cli"], stats):
                rows.append(dict(tag=tag, method=name, yaw=yaw, pitch=pitch, **row))
            if stats[1]["depth_mae"] > worst:
                worst = stats[1]["depth_mae"]
                z, p = reference
                d, q = new
                same = np.isfinite(z) & np.isfinite(d)
                err = np.zeros((384, 384, 3), dtype=np.uint8)
                err[:] = [32, 39, 48]
                e = np.clip(abs(z[same] - d[same]) / 16, 0, 1)
                err[same] = np.array([42, 80, 105]) + e[:, None] * [210, 100, -65]
                err[np.isfinite(z) ^ np.isfinite(d)] = [248, 79, 116]
                chosen = (
                    yaw,
                    pitch,
                    [photo(*a) for a in [reference, old, new]]
                    + [Image.fromarray(err).convert("RGBA")],
                )
        yaw, pitch, images = chosen
        for i, (label, im) in enumerate(
            zip(
                [
                    f"{tag}  /  {yaw:.1f}, {pitch:.1f}",
                    "Prior" if real else "Library",
                    "Candidate",
                    "Depth error",
                ],
                images,
            )
        ):
            pen.text((i * 384 + 12, j * 414 + 3), label, font=font)
            board.paste(im, (i * 384, j * 414 + 28), im)
        a, b = rows[-48::2], rows[-47::2]
        print(tag, "worst", round(worst, 3), flush=True)
        for k in ["iou", "depth_mae", "normal_deg"]:
            x, y = [np.array([r[k] for r in group]) for group in (a, b)]
            print(
                k,
                x.mean().round(4),
                y.mean().round(4),
                int(((x < y) if k == "iou" else (x > y)).sum()),
                flush=True,
            )
    board.save(dest / "verified/worst.png")
    with (dest / "verified/stress.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
