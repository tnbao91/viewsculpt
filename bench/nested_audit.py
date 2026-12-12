"""Reopen selected files and audit at 12 cameras omitted from reconstruction."""

import csv
import shutil
import sys

import numpy as np
from nested import choose
from PIL import Image, ImageDraw, ImageFont
from plane_review import Mesh, dest, names, photo, read, samples, score, target, verify

from audit import plot

root = dest.parent / "nested"


def files(tag):
    if tag in ("switches", "thin"):
        folder = dest / tag / "auto"
        d = folder / "nested"
        prior = next(
            folder / o["path"]
            for o in read(folder / "run.json")["options"]
            if not o["path"].startswith("nested/") and o["accepted"]
        )
    else:
        d = root / tag
        folder = dest / tag
        if tag != "robot":
            folder = folder / ("base" if tag == "surface" else "auto")
        prior = folder / "candidate.glb"
    record = read(d / "decision.json")
    win = choose(record["trials"])
    assert win == record["selected"], (tag, win, record["selected"])
    return prior, d / win if win else prior, d / "decision.json"


def run(tags):
    rows = []
    panel = Image.new("RGB", (1068, 48 + 212 * len(tags)), "#202730")
    draw = ImageDraw.Draw(panel)
    for i, title in enumerate(["Reference", "Before", "After"]):
        draw.text(
            (i * 356 + 17, 11),
            title,
            font=ImageFont.load_default(size=22),
            fill="white",
        )
    for j, tag in enumerate(tags):
        a, b, decision = files(tag)
        gt = target(tag)
        refs = dict(samples(gt))
        models = {"Reference": gt}
        folder = root / "release" / tag
        folder.mkdir(exist_ok=True, parents=True)
        shutil.copy(decision, folder / "decision.json")
        print(tag, b, flush=True)
        for label, path in [("Before", a), ("After", b)]:
            output = folder / (label.lower() + ".glb")
            shutil.copy(path, output)
            m = Mesh.load(output)
            models[label] = m
            info = verify(m, 0 if tag == "robot" else 2)
            for key, obs in samples(m):
                rows.append(
                    dict(
                        tag=tag,
                        method=label,
                        angle=key,
                        group="input" if key in names else "novel",
                        **score(refs[key], obs),
                    )
                )
            print(
                label,
                info,
                np.array(
                    [
                        np.mean([r[k] for r in rows[-12:]])
                        for k in ("iou", "depth_mae", "normal_deg", "detail_corr")
                    ]
                ).round(5),
            )
        plot(f"nested/release/{tag}/masks.png", models, [*names, 37, -45], errors=True)
        for i, m in enumerate(models.values()):
            angle = -43 if tag == "robot" else 37
            im = photo(*m.render(angle, 550 if tag == "robot" else 350))
            left = 155 if tag == "robot" else 0
            top = 38 if tag == "robot" else 52
            im = im.crop((left, top, left + 350, top + 202))
            pos = (3 + i * 356, 48 + j * 212)
            panel.paste(im, pos, im)
            draw.text(
                (pos[0] + 7, pos[1] + 3),
                tag,
                fill="white",
                font=ImageFont.load_default(size=15),
                stroke_width=2,
                stroke_fill="#202730",
            )
        if tag == "robot":
            for label, m in models.items():
                z = m.render("front", 192)[0]
                print(
                    label,
                    "face MAE",
                    np.mean(abs(z[37:73, 61:131] - refs["front"][0][37:73, 61:131])),
                    "centers",
                    z[54, [79, 95, 112]],
                )
    out = root / "release"
    panel.save(out / "comparison.png")
    with (out / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run(sys.argv[1:] or ["robot", "keys", "mixed", "surface", "switches", "thin"])
