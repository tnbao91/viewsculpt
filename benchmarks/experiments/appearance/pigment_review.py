"""Compare the actual exported colored GLBs, including errors on novel rays."""

import csv
import importlib.util
import json
import sys

import numpy as np
from detail_distance import errors
from detail_raking import render_panel
from pigment_cases import Mesh, names, out, photo, samples, shape, verify
from pigment_stress import variations
from PIL import Image, ImageDraw, ImageFont

from audit import plot
from viewsculpt.mesh import raster
from viewsculpt.metrics import score
from viewsculpt.pigment import separate

folder = out / "release"


def check(case):
    tag, _, mode = case.partition("-")
    ref = shape(tag)
    views = next(v for label, v, _ in variations(tag) if label == (mode or "hard"))
    corrected, report = separate(views)
    if not mode:
        module = importlib.util.spec_from_file_location(
            "viewsculpt.old_pigment", out / "isolate/viewsculpt/pigment.py"
        )
        initial = importlib.util.module_from_spec(module)
        module.loader.exec_module(initial)
        original, _ = initial.separate(views)
        assert all(
            np.array_equal(v.rgb, o.rgb)
            for v, o in zip(corrected, original, strict=True)
        )
    base = out / f"relief19-{case}.glb"
    new = out / f"{'pigment20' if mode else 'pigment'}-{case}.glb"
    old, obj = Mesh.load(base), Mesh.load(new)
    assert (
        json.loads(new.with_suffix(".json").read_text())["paint_separation"]["changed"]
        == report["changed"]
        > 0
    )
    models = {"Reference": ref, "audit.19": old, "audit.20": obj}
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
    plot("pigment/release/" + case + ".png", models, [37, 65, 125, -45], True)
    render_panel(case, 37, ref, old, obj, folder, ["audit.19", "audit.20"])
    n = 192
    panel = Image.new("RGB", (5 * n, 4 * (n + 25)), "#182029")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=13)
    for i, (v, c) in enumerate(zip(views, corrected, strict=True)):
        z, rgb = raster(
            obj.vertices @ v.R.T * 96, obj.faces, obj.colors.astype(float), n
        )
        layers = [
            ("Input", v.rgb, v.mask),
            ("Geometry input", c.rgb, v.mask),
            ("GLB vertex color", rgb, np.isfinite(z)),
            (
                "GLB geometry",
                np.asarray(photo(*obj.render(v.name, n)))[:, :, :3],
                np.isfinite(z),
            ),
        ]
        for j, (label, a, m) in enumerate(layers):
            left, top = i * n, j * (n + 25)
            draw.text(
                (left + 5, top + 3), f"{label} / {v.name}", fill="white", font=font
            )
            panel.paste(
                Image.fromarray(
                    np.where(m[:, :, None], a, [24, 32, 41]).astype("uint8")
                ),
                (left, top + 25),
            )
    panel.save(folder / f"{case}-inputs.png")


if __name__ == "__main__":
    for case in sys.argv[1:]:
        check(case)
