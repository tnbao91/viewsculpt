"""Re-render stored GLBs and probe reconstruction with known geometry. No AI required."""

import csv

import numpy as np
from fixtures import OUT, ROOT, photo
from PIL import Image, ImageDraw, ImageFont
from research_geometry import reconstruct

from viewsculpt import Mesh, View
from viewsculpt.metrics import score

dest = ROOT / "audit"
dest.mkdir(exist_ok=True)
angles = [
    "front",
    37,
    65,
    "right",
    125,
    155,
    "back",
    -135,
    "left",
    -45,
    "top",
    "bottom",
]
rows = []


def measure(tag, truth, variants):
    for a in angles:
        ref = truth.render(a, 192)
        for name, obj in variants.items():
            rows.append(
                dict(asset=tag, variant=name, angle=a, **score(ref, obj.render(a, 192)))
            )


def calibrated(views):
    # Diagnostic only. Requires absolute camera-space depths from registered views.
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    from viewsculpt.volume import lifted

    n = len(views[0].mask)
    axis = np.arange(n, dtype="f") - (n - 1) / 2
    field = np.full((n, n, n), 3, dtype="f")
    for view in views:
        i = np.argmax(abs(view.R[2]))
        z = axis.reshape([n if j == i else 1 for j in range(3)]) * view.R[2, i]
        cap = lifted(np.where(view.mask, view.depth, -2 * n), view.R)
        np.minimum(field, cap - z, out=field)
    v, f, *_ = marching_cubes(
        gaussian_filter(np.maximum(field, -3), 0.92), 0, allow_degenerate=False
    )
    v = v.astype(float) - (n - 1) / 2
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v * 2 / n, f)


def probe(truth):
    views = []
    for name in ["front", "left", "back", "right", "top"]:
        z, p = truth.render(name, 192)
        mask = np.isfinite(z)
        views.append(
            View(
                name,
                np.asarray(photo(z, p))[..., :3].copy(),
                mask,
                p.copy(),
                np.where(mask, z, 0.0),
            )
        )

    def run(v):
        return reconstruct(v, size=192, model=None, aligned=True).mesh

    three = run(views[:3])
    five = run(views)
    control = calibrated(views)
    control.save(dest / "control.glb")
    for v in (views[1], views[3], views[4]):
        v.depth = None
    partial = run(views)
    print(
        "Same vertices and faces without side/top depths",
        np.array_equal(five.vertices, partial.vertices),
        np.array_equal(five.faces, partial.faces),
        flush=True,
    )
    return {"oracle3": three, "oracle5": five, "control": control}


def plot(filename, models, columns, errors=False):
    n = 248
    chart = Image.new("RGB", (len(columns) * n, len(models) * (n + 32)), "#202730")
    d = ImageDraw.Draw(chart)
    font = ImageFont.load_default(size=16)
    for j, (label, obj) in enumerate(models.items()):
        for i, a in enumerate(columns):
            x, y = i * n, j * (n + 32)
            z, p = obj.render(a, n)
            layer = photo(z, p)
            chart.paste(layer, (x, y + 32), layer)
            d.text((x + 10, y + 7), f"{label}  /  {a}", font=font, fill="white")
            if errors and j:
                t = np.isfinite(next(iter(models.values())).render(a, n)[0])
                b = np.isfinite(z)
                for mask, c in [(t & ~b, "#ff6875"), (b & ~t, "#34dfed")]:
                    d.point(
                        [
                            (int(u) + x, int(v) + y + 32)
                            for v, u in zip(*np.where(mask))
                        ],
                        fill=c,
                    )
    chart.save(dest / filename)


if __name__ == "__main__":
    for tag in ["otter", "seal", "panel", "bowl", "loop"]:
        folder = OUT / tag
        truth = Mesh.load(folder / "truth.glb")
        models = {k: Mesh.load(folder / (k + ".glb")) for k in ["one", "three"]}
        if tag == "otter":
            models.update(probe(truth))
            plot(
                "otter.png",
                {
                    "Reference": truth,
                    "MoGe 3": models["three"],
                    "Exact maps 5": models["oracle5"],
                    "Direct depth 5": models["control"],
                },
                [37, 65, -135, "top"],
                True,
            )
            models["high"] = Mesh.load(folder / "high.glb")
        measure(tag, truth, models)
    with (dest / "scores.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    examples = {k: Mesh.load(OUT / (k + ".glb")) for k in ["color", "knight"]}
    plot("examples.png", examples, ["front", 37, "left", "top"])
    for k, m in examples.items():
        print(k, np.ptp(m.vertices, axis=0), len(m.faces))
