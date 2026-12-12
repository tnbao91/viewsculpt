"""Inspect remeshed GLBs on withheld cameras, full surfaces and cross-sections."""

import csv
import json
import sys

import numpy as np
from body_probe import grid
from detail_distance import errors
from detail_raking import render_panel
from freeform import Mesh, samples, verify
from groove_cases import out
from groove_detect import current, root
from PIL import Image, ImageDraw, ImageFont
from sweep_probe import names

from audit import plot
from viewsculpt.grooves import restore
from viewsculpt.metrics import score

folder = out / "release"


def sections(tag, models, volumes):
    chart = Image.new("RGB", (3 * 390, 4 * 422), "#182029")
    draw = ImageDraw.Draw(chart)
    font = ImageFont.load_default(size=16)
    rows = {
        "fandisk": [65, 91, 126, 138],
        "steps": [63, 106, 132, 145],
        "ramp": [75, 100, 121, 135],
    }.get(tag, [64, 88, 110, 130])
    for j, y in enumerate(rows):
        for i, key in enumerate(models):
            x0, y0 = i * 390, j * 422
            draw.text((x0 + 12, y0 + 6), f"{key}  /  y = {y}", font=font, fill="white")
            a = volumes[0][y].T[::-1]
            b = volumes[i][y].T[::-1]
            for mask, c in [
                (a & b, "#b6c1cf"),
                (a & ~b, "#ff6875"),
                (b & ~a, "#34dfed"),
            ]:
                for r, k in zip(*np.nonzero(mask), strict=True):
                    x = x0 + 3 + int(k) * 2
                    h = y0 + 32 + int(r) * 2
                    draw.rectangle((x, h, x + 1, h + 1), fill=c)
    chart.save(folder / f"{tag}-sections.png")


def check(tag):
    ref, vs, _, m = current(tag)
    if tag in ("panel", "turned", "paint", "blank", "steps", "ramp"):
        p = (root if tag in ("steps", "ramp") else out) / f"relief19-{tag}.glb"
        info = json.loads(p.with_suffix(".json").read_text())["grooves"]
        obj = Mesh.load(p)
    else:
        obj, info = restore(m, vs)
        assert obj is m
    (folder / f"{tag}-grooves.json").write_text(
        json.dumps(info, indent=2, allow_nan=False)
    )
    models = {"Reference": ref, "audit.18": m, "audit.19": obj}
    print(tag, "selected", info["selected"], flush=True)
    refs = dict(samples(ref))
    vols = []
    if tag in ("steps", "ramp", "panel", "turned", "paint", "blank"):
        verify(ref, None)
        vols.append(grid(ref, 192, 0, 192))
    with (folder / f"{tag}.csv").open("w") as file:
        w = csv.writer(file)
        keys = ["iou", "depth_mae", "normal_deg", "detail_corr", "detail_mae"]
        w.writerow(["version", "group", "angle", "miss", "extra", *keys])
        for name, mesh in list(models.items())[1:]:
            stats = verify(mesh, None)
            rows = []
            for k, pair in samples(mesh):
                a, b = np.isfinite(refs[k][0]), np.isfinite(pair[0])
                q = score(refs[k], pair)
                row = [q[key] for key in keys]
                group = "input" if k in names else "novel"
                w.writerow([name, group, k, (a & ~b).sum(), (b & ~a).sum(), *row])
                if group == "novel":
                    rows.append(row)
            assert len(rows) == 12
            d = np.r_[errors(mesh, ref), errors(ref, mesh)]
            stats.update(
                distance=float(d.mean()),
                p95=float(np.percentile(d, 95)),
                over1=float((d > 1).mean()),
                worst=min(x[0] for x in rows),
            )
            stats.update(dict(zip(keys, np.mean(rows, axis=0), strict=True)))
            if vols:
                a = vols[0]
                b = grid(mesh, 192, 0, 192)
                vols.append(b)
                stats.update(
                    volume=float((a & b).sum() / (a | b).sum()),
                    missing=int((a & ~b).sum()),
                    excess=int((~a & b).sum()),
                )
            (folder / f"{tag}-{name}.json").write_text(
                json.dumps(stats, indent=2, allow_nan=False)
            )
            print(
                tag,
                name,
                np.round(np.mean(rows, axis=0), 5),
                stats["distance"],
                stats.get("volume"),
                flush=True,
            )
    if info["selected"] == 0:
        assert np.array_equal(obj.vertices, m.vertices) and np.array_equal(
            obj.faces, m.faces
        )
    if vols:
        sections(tag, models, vols)
    if not vols:
        return
    plot(f"relief19/release/{tag}.png", models, [37, 65, 125, -45], True)
    plot(f"relief19/release/{tag}-input.png", models, names, True)
    render_panel(
        tag,
        {"bimba": -45, "fandisk": -45, "nefertiti": 65}.get(tag, 37),
        ref,
        m,
        obj,
        folder,
        ["audit.18", "audit.19"],
    )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        check(tag)
