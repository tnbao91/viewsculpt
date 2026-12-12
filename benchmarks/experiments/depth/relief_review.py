"""Reopen the candidate GLBs and score face regions and the full mesh independently."""

import csv
import json

import numpy as np
from body_build import verify
from PIL import Image
from relief_run import dest, folder, names
from relief_score import aggregate, board, cub, measure, targets, truth
from transfer_review import samples

from audit import plot
from viewsculpt import Mesh
from viewsculpt.metrics import score

hare = {
    "eyes": [([s * 14, 15, 33], [5, 7, 4]) for s in (-1, 1)],
    "nose": [([0, 9, 39], [4, 3, 3])],
    "muzzle": [([s * 6, 6, 34], [8, 6, 5]) for s in (-1, 1)],
    "head": [([0, 13, 3], [44, 33, 32])],
}
fresh = {
    "eyes": [([-4 + s * 14, 35, 34], [5, 6, 4]) for s in (-1, 1)],
    "nose": [([-4, 23, 41], [6, 4, 3])],
    "muzzle": [([-4, 19, 34], [14, 10, 8])],
    "head": [([-4, 29, 3], [40, 43, 33])],
}
cases = [
    "side/cub",
    "drift/hare",
    "fresh/fresh",
    "drift/cub",
    "world/hare",
    "fresh/plain",
    "fresh/badge",
    "drift/rook",
    "drift/robot",
    "drift/otter",
]


def save(rows, name):
    with (dest / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def review():
    regions = []
    total = []
    strips = []
    for spec in cases:
        mode, tag = spec.split("/")
        base, source = folder(mode, tag)
        gt = Mesh.load(base / "truth.glb") if mode == "fresh" else truth(tag)
        prior = Mesh.load(source / "candidate.glb")
        out = dest / "final" / spec
        decision = json.loads((out / "decision.json").read_text())
        accepted = decision["status"] == "accepted"
        assert (out / "relief.glb").exists() == accepted
        new = Mesh.load(out / "relief.glb") if accepted else prior
        verify(new, verify(prior, None)["euler"])
        models = {
            "Target": gt,
            "Before": prior,
            "After" if accepted else "Retained": new,
        }
        plot(
            f"relief/final/{spec}/masks.png",
            models,
            ["front", "left", "right", "back", "top", 37, -45],
            errors=True,
        )
        refs = dict(samples(gt))
        summary = {}
        for label, m in [("before", prior), ("after", new)]:
            results = []
            for k, r in samples(m):
                result = score(refs[k], r)
                total.append(
                    dict(
                        case=spec,
                        method=label,
                        angle=k,
                        group="input" if k in names else "novel",
                        **result,
                    )
                )
                if k not in names:
                    results.append(result)
            summary[label] = [
                round(float(np.mean([r[k] for r in results])), 5)
                for k in ("iou", "depth_mae", "normal_deg", "detail_corr")
            ]
        print(spec, decision["status"], summary, flush=True)
        if accepted:
            area = {"fresh": fresh, "hare": hare, "cub": cub}[tag]
            ref = targets(gt, area)
            for label, m in [("before", prior), ("after", new)]:
                stats = measure(m, ref)
                assert len(stats) == 24
                regions.extend(dict(case=spec, method=label, **row) for row in stats)
                print(
                    label,
                    {k: list(map(float, val)) for k, val in aggregate(stats)},
                    flush=True,
                )
            center = {"fresh": (-4, 30, 34), "hare": (0, 13, 33), "cub": (5, 34, 39)}[
                tag
            ]
            board(models, out / "face.png", center)
            if spec in cases[:3]:
                with Image.open(out / "face.png") as im:
                    strips.append(im.crop((0, 257, 966, 514)))
    img = Image.new("RGB", (966, 257 * len(strips)))
    for i, line in enumerate(strips):
        img.paste(line, (0, i * 257))
    img.save(dest / "comparison.png")
    save(regions, "face.csv")
    save(total, "global.csv")


if __name__ == "__main__":
    review()
