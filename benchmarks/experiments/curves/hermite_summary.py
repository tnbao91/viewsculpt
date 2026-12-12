"""Check published wheel, exported meshes, and paired per-angle regressions."""

import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from hermite_cases import out

folder = out / "release"
with zipfile.ZipFile(next(folder.glob("*.whl"))) as z:
    files = [
        p for p in Path("src/viewsculpt").iterdir() if p.suffix in (".py", ".swift")
    ]
    for p in files:
        key = "viewsculpt/" + p.name
        assert (
            p.read_bytes() == z.read(key) == (out / "final/isolate" / key).read_bytes()
        )
    print(len(files), "wheel files match")
tags = sys.argv[1:] or [
    "spot",
    "round",
    "tortoise",
    "beam",
    "pig",
    "lean",
    "flat",
    "stanford-bunny",
    "beast",
]
diffs = []
with (folder / "paired.csv").open("w") as f:
    w = csv.writer(f)
    keys = ["iou", "depth_mae", "normal_deg", "distance", "p95"]
    w.writerow(
        [
            "case",
            "version",
            *keys,
            "input_miss",
            "input_extra",
            "foot_iou",
            "correct_sections",
            "sections",
        ]
    )
    for tag in tags:
        data = list(csv.DictReader((folder / f"{tag}.csv").open()))
        feet = folder / f"{tag}-feet.csv"
        rows = list(csv.DictReader(feet.open())) if feet.exists() else []
        count = [r["components"] for r in rows if r["model"] == "Reference"]
        values = []
        for version in ["audit.21", "audit.22"]:
            stats = json.loads((folder / f"{tag}-{version}.json").read_text())
            assert stats["pairs"] == stats["meshlab_faces"] == 0
            x = [r for r in data if r["version"] == version]
            assert len(x) == 17 and all(r["group"] == "novel" for r in x[5:])
            values.append(np.array([[float(r[k]) for k in keys[:3]] for r in x]))
            cuts = [r for r in rows if r["model"] == version]
            iou = np.mean([float(r["iou"]) for r in cuts]) if cuts else ""
            correct = sum(
                r["components"] == c for r, c in zip(cuts, count, strict=True)
            )
            w.writerow(
                [
                    tag,
                    version,
                    *[stats[k] for k in keys],
                    *[sum(int(r[k]) for r in x[:5]) for k in ["miss", "extra"]],
                    iou,
                    correct,
                    len(count),
                ]
            )
        d = (values[1] - values[0]) * [-1, 1, 1]
        diffs.append(d)
        print(
            tag,
            "novel regressions",
            np.sum(d[5:] > 0, 0),
            "input regressions",
            np.sum(d[:5] > 0, 0),
            "max",
            np.round(d[5:].max(0), 6),
        )
        if tag == "spot":
            for r, row in zip(x, d, strict=True):
                print(r["angle"], np.round(row, 5))
for group, d in [
    ("input", np.vstack([v[:5] for v in diffs])),
    ("novel", np.vstack([v[5:] for v in diffs])),
]:
    print(group, len(d), "improved", np.sum(d < 0, 0), "worse", np.sum(d > 0, 0))
