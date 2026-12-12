"""Measure the actual output under identical neutral illumination and novel poses."""

import csv
import json
import sys

import numpy as np
from body_build import verify
from fixtures import photo
from lamp_data import names, root, truth
from PIL import Image, ImageDraw, ImageFont
from transfer_review import samples
from under_eval import dest

from viewsculpt import Mesh
from viewsculpt.metrics import score


def review(mode, tags):
    w = 268
    path = root / mode
    rotated = mode == "world"
    board = Image.new("RGB", (w * (5 + rotated), (w + 30) * len(tags)), "#1c222c")
    pen = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=17)
    rows = []
    for j, tag in enumerate(tags):
        folder = path / tag
        ref = truth(tag)
        refs = dict(samples(ref))
        layers = [
            ("Input / front", Image.open(folder / "front.png").resize((w, w))),
            ("Target", photo(*ref.render(-45, w))),
        ]
        prior = folder / "prior/start.glb"
        assert prior.read_bytes() == (folder / "auto/start.glb").read_bytes()
        methods = [
            ("prior", folder / "prior/candidate.glb"),
            ("auto", folder / "auto/candidate.glb"),
            ("fixed", dest / "verified" / tag / "feet.glb"),
        ]
        if rotated:
            assert prior.read_bytes() == (folder / "rotated/start.glb").read_bytes()
            methods.insert(2, ("world", folder / "rotated/candidate.glb"))
        for name, src in methods:
            mesh = Mesh.load(src)
            check = verify(mesh, None)
            for key, p in samples(mesh):
                rows.append(
                    dict(
                        tag=tag,
                        method=name,
                        angle=key,
                        group="input" if key in names else "novel",
                        **check,
                        **score(refs[key], p),
                    )
                )
            layers.append(
                (
                    dict(
                        prior="Shared",
                        auto="Per view" if rotated else "Adaptive",
                        world="World fit",
                        fixed="Fixed inputs",
                    )[name],
                    photo(*mesh.render(-45, w)),
                )
            )
            results = [
                r
                for r in rows
                if r["tag"] == tag and r["method"] == name and r["group"] == "novel"
            ]
            print(
                tag,
                name,
                *[
                    round(np.mean([r[k] for r in results]), 5)
                    for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]
                ],
            )
        for i, (title, img) in enumerate(layers):
            y = j * (w + 30)
            pen.text((i * w + 5, y + 6), tag + " / " + title, font=font)
            board.paste(img, (i * w, y + 30), img)
        data = json.loads((folder / "auto/run.json").read_text())
        print(
            tag,
            data["lighting"]["shared"],
            data["lighting"]["per_view"],
            data["chosen"],
        )
    board.save(path / "compare.png")
    with (path / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    review(sys.argv[1], sys.argv[2:])
