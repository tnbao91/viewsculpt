"""Compare the actual exported colored GLBs, including errors on novel rays."""

import csv
import json
import sys

import numpy as np
from arch_cases import case as load_case
from arch_cases import folder as root
from body_probe import grid
from detail_distance import errors
from detail_raking import render_panel
from freeform import reference
from hermite_cases import fixture, out
from pigment_cases import Mesh, names, samples, verify
from pigment_legs import parts
from PIL import Image, ImageDraw, ImageFont

from audit import plot
from viewsculpt.metrics import score

folder = out / "release"


def check(case):
    if case in ("beast", "stanford-bunny"):
        ref = reference(case)
        old = Mesh.load(out / f"arches-{case}.glb")
    elif case in ("pig", "lean", "flat"):
        ref = fixture(case)
        old = Mesh.load(out / f"arches-{case}.glb")
    else:
        ref, _, _ = load_case(case)
        old = Mesh.load(root / f"arches-{case}.glb")
    current = root if case in ("round", "tortoise", "beam") else out
    obj = Mesh.load(current / f"hermite-{case}.glb")
    report = json.loads((current / f"hermite-{case}.json").read_text())
    print(case, report["normal_fit"], flush=True)
    models = {"Reference": ref, "audit.21": old, "audit.22": obj}
    refs = dict(samples(ref))
    with (folder / f"{case}.csv").open("w") as file:
        w = csv.writer(file)
        keys = ["iou", "depth_mae", "normal_deg", "detail_corr", "detail_mae"]
        w.writerow(["version", "group", "angle", "miss", "extra", *keys])
        for name, m in list(models.items())[1:]:
            stats = verify(m, None)
            rows = []
            for k, pair in samples(m):
                a, b = np.isfinite(refs[k][0]), np.isfinite(pair[0])
                row = score(refs[k], pair)
                vals = [row[key] for key in keys]
                group = "input" if k in names else "novel"
                w.writerow([name, group, k, (a & ~b).sum(), (b & ~a).sum(), *vals])
                if group == "novel":
                    rows.append(vals)
            assert len(rows) == 12
            d = np.r_[errors(m, ref), errors(ref, m)]
            stats.update(
                distance=float(d.mean()),
                p95=float(np.percentile(d, 95)),
                over1=float(np.mean(d > 1)),
            )
            stats.update(dict(zip(keys, np.mean(rows, axis=0), strict=True)))
            (folder / f"{case}-{name}.json").write_text(
                json.dumps(stats, indent=2, allow_nan=False)
            )
            print(
                case, name, np.round(np.mean(rows, 0), 5), stats["distance"], flush=True
            )
    plot("hermite/release/" + case + ".png", models, [37, 65, 125, -45], True)
    render_panel(case, 37, ref, old, obj, folder, ["audit.21", "audit.22"])

    plot("hermite/release/" + case + "-inputs.png", models, names, True)
    if case in ("beast", "stanford-bunny"):
        return
    vols = [grid(obj, 192, 0, 192) for obj in models.values()]
    ys = np.flatnonzero([len(parts(a)) >= 4 for a in vols[0]])
    ys = ys[ys >= 96]
    if not len(ys):
        return

    with (folder / f"{case}-feet.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["y", "model", "components", "missing", "extra", "iou"])
        for name, vol in zip(models, vols, strict=True):
            ious = []
            counts = []
            for y in ys:
                a, b = vols[0][y], vol[y]
                iou = (a & b).sum() / (a | b).sum()
                counts.append(len(parts(b)))
                ious.append(iou)
                w.writerow([y, name, counts[-1], (a & ~b).sum(), (b & ~a).sum(), iou])
            print(name, np.mean(ious), np.unique(counts, return_counts=True))
    rows = np.unique(np.percentile(ys, [0, 25, 80], method="nearest")).astype(int)
    u, v = np.where(vols[0][rows].any(axis=0))
    cx, cy = int((v.min() + v.max()) / 2), int((u.min() + u.max()) / 2)
    half = max(
        54,
        int(np.ceil((u.max() - u.min()) / 2)) + 8,
        int(np.ceil((v.max() - v.min()) / 2)) + 8,
    )
    sheet = Image.new("RGB", (3 * 298, len(rows) * 320), "#182029")
    d = ImageDraw.Draw(sheet)
    for i, y in enumerate(rows):
        for j, (name, vol) in enumerate(zip(models, vols, strict=True)):
            a, b = vols[0][y], vol[y]
            img = np.full((*a.shape, 3), [24, 32, 41], dtype="uint8")
            img[a & b] = [194, 208, 216]
            img[a & ~b] = [255, 92, 100]
            img[b & ~a] = [55, 212, 226]
            thumb = (
                Image.fromarray(img)
                .crop((cx - half, cy - half, cx + half, cy + half))
                .resize((282, 282), 0)
            )
            sheet.paste(thumb, (j * 298 + 8, i * 320 + 30))
            d.text(
                (j * 298 + 10, i * 320 + 6),
                f"{name}   /   y = {y}   /   {len(parts(b))} parts",
                font=ImageFont.load_default(size=16),
                fill="white",
            )
    sheet.save(folder / f"{case}-feet.png")


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        check(tag)
