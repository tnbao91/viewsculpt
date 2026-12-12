"""Compare the end-to-end outputs against library defaults using only exported GLBs."""

import csv

import numpy as np
from fixtures import photo
from lod_repair import issues, validate
from PIL import Image, ImageDraw, ImageFont
from transfer_build import inputs
from transfer_clean import clean
from transfer_review import dest, names, samples, tags

from audit import plot
from viewsculpt import Mesh, prepare
from viewsculpt.metrics import score


def run():
    cases = (*tags, "robot")
    board = Image.new("RGB", (4 * 265, len(cases) * 282), "#202730")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=16)
    rows = []
    for j, tag in enumerate(cases):
        folder = dest / "verified" / tag
        gt = Mesh.load(dest / tag / "truth.glb")
        base = Mesh.load(dest / tag / "library.glb")
        refined = Mesh.load(folder / "candidate.glb")
        start, _ = clean(
            Mesh.load(folder / "start.glb"), prepare(inputs(tag), 192, aligned=True)
        )
        expected = validate(start)
        validate(refined, expected)
        models = {"Target": gt, "Library": base, "Candidate": refined}
        refs = dict(samples(gt))
        for key, m in [
            ("Library", base),
            ("Edge", Mesh.load(folder / "edge.glb")),
            ("Candidate", refined),
        ]:
            bad, stats = issues(m)
            if key == "Candidate" and len(bad):
                raise ValueError(tag)
            for angle, p in samples(m):
                rows.append(
                    dict(
                        tag=tag,
                        method=key,
                        angle=angle,
                        group="input" if angle in names else "novel",
                        faces=len(m.faces),
                        euler=validate(m),
                        **stats,
                        **score(refs[angle], p),
                    )
                )
            group = rows[-12:]
            print(
                tag,
                key,
                len(m.faces),
                validate(m),
                stats["pairs"],
                *[
                    round(np.mean([r[k] for r in group]), 5)
                    for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]
                ],
                round(min(r["iou"] for r in group), 5),
                flush=True,
            )
        plot(f"transfer/verified/{tag}/angles.png", models, ["front", 37, -45, 125])
        plot(f"transfer/verified/{tag}/mask.png", models, names, True)
        for i, (label, m, angle) in enumerate(
            [
                ("Target", gt, -45),
                ("Library", base, -45),
                ("Candidate", refined, -45),
                ("Candidate", refined, 125),
            ]
        ):
            x, y = i * 265, j * 282
            layer = photo(*m.render(angle, 254))
            board.paste(layer, (x + 5, y + 26), layer)
            draw.text(
                (x + 12, y + 5),
                f"{tag}  /  {label}  /  {angle}",
                font=font,
                fill="#fbfbfb",
            )
    board.save(dest / "verified/comparison.png")
    with (dest / "verified/scores.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run()
