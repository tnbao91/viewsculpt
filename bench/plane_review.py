"""Evaluate known geometry after the CLI has chosen its output."""

import csv

import numpy as np
from body_build import verify
from filter_trial import review
from fixtures import OUT, photo
from lamp_data import truth
from PIL import Image, ImageDraw, ImageFont
from plane_probe import dest, names
from plane_trial import flat
from transfer_review import samples
from warp_batch import out
from warp_build import read

from audit import plot
from viewsculpt import Mesh
from viewsculpt.metrics import score


def paths(tag):
    if tag in ["robot", "panel", "seal"]:
        case = "drift/robot" if tag == "robot" else tag
        folder = (
            out.parent / "regular" / case
            if tag == "robot"
            else out.parent / "objects" / tag / "regular"
        )
        path = dest / "final" / case
        return folder / read(folder / "decision.json")["selected"], path / read(
            path / "decision.json"
        )["selected"]
    folder = dest / tag
    if tag in ("radio", "console"):
        return folder / "base/candidate.glb", dest / "final" / tag / "recess.glb"
    if tag == "raised":
        return folder / "base/edge.glb", folder / "base/candidate.glb"
    return folder / "auto/edge.glb", folder / "combined/candidate.glb"


def target(tag):
    if tag == "robot":
        return truth(tag)
    if tag in ("panel", "seal"):
        return Mesh.load(OUT / tag / "truth.glb")
    return Mesh.load(dest / tag / "target.glb")


def run():
    rows = []
    tags = ["robot", "radio", "console", "panel", "seal", "raised", "shallow", "deep"]
    image = Image.new("RGB", (3 * 354, 3 * 326), "#202730")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    for tag in tags:
        gt = target(tag)
        a, b = paths(tag)
        models = {"Target": gt, "Prior": Mesh.load(a), "Final": Mesh.load(b)}
        refs = dict(samples(gt))
        import trimesh

        reference = trimesh.Trimesh(gt.vertices, gt.faces, process=False)
        assert reference.is_volume and reference.body_count == 1
        expected = reference.euler_number
        print(
            tag,
            "reference faces below area threshold",
            int((reference.area_faces < 1e-12).sum()),
        )
        print(tag, "target Euler", expected, flush=True)
        plot(f"plane/{tag}-masks.png", models, [*names, 37, -52], errors=True)
        for i, (k, m) in enumerate(models.items()):
            if tag in tags[:3]:
                angle = {"robot": -42, "radio": -48, "console": 35}[tag]
                im = photo(*m.render(angle, 348))
                x = 354 * i
                y = tags.index(tag) * 326
                image.paste(im, (x, y), im)
                draw.text(
                    (x + 8, y + 4), f"{tag} / {k} / {angle}°", fill="white", font=font
                )
            if k == "Target":
                continue
            checks = verify(m, expected)
            print(
                k,
                checks["faces"],
                review(m, refs).round(5),
                flat(m, refs).round(4),
                flush=True,
            )
            for key, obs in samples(m):
                rows.append(
                    dict(
                        tag=tag,
                        method=k,
                        angle=key,
                        kind="input" if key in names else "novel",
                        **score(refs[key], obs),
                    )
                )
    image.save(dest / "comparison.png")
    with (dest / "scores.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for method in ["Prior", "Final"]:
        data = np.array(
            [
                [r[k] for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]]
                for r in rows
                if r["method"] == method
                and r["kind"] == "novel"
                and r["tag"] in tags[:6]
            ]
        )
        print(method, len(data), data.mean(0))
        if method == "Prior":
            old = data
        else:
            print("improved", ((data - old) * [1, -1, -1, 1] > 0).sum(0))


if __name__ == "__main__":
    run()
