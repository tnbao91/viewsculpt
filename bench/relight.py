"""New illumination on exported geometry with real PNG vs synthetic evidence."""

import csv

import numpy as np
from fixtures import photo
from fusion_report import summarize
from micro_surface import divide, mark, solve
from model_audit import OUT, ROOT, names
from scipy import ndimage as nd
from signal_audit import dest, detail, region, target
from weighted_audit import topology

from audit import plot
from viewsculpt import Mesh, prepare


def relight(obs, direction):
    return np.maximum(0, obs[1] @ direction) * 135 + 75


def test(obj, angle):
    m, ref, blank = region(384, angle)
    z, p = obj.render(angle, 384)
    common = np.isfinite(z) & np.isfinite(ref[0])
    dirs = np.array([[1, 0.2, 0.55], [-0.45, -1, 0.65], [0, 1, 0.1]], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    errors = np.stack([abs(relight((z, p), d) - relight(ref, d)) for d in dirs])
    # A sparse discontinuity of the reference does not count as an interior fold.
    interior = nd.binary_erosion(common, iterations=3)
    front = interior & (p[:, :, 2] > 0.65) & (ref[1][:, :, 2] > 0.65)

    def rough(n):
        return np.linalg.norm(n - nd.gaussian_filter(n, (1, 1, 0)), axis=-1)

    flat = front & (rough(ref[1]) < 0.03)
    return dict(
        lines_mae=errors[:, common & m].mean(),
        overall_mae=errors[:, common].mean(),
        rough=rough(p)[flat].mean(),
        **detail((z, p), 384, angle),
    )


def run():
    truth, _ = target()
    base = Mesh.load(ROOT / "audit/weighted/trial/weighted-support.glb")
    views = {
        "native": prepare(
            {a: photo(*truth.render(a, 384)) for a in names}, 384, aligned=True
        ),
        "png": prepare(
            {a: OUT / "otter" / f"{a}.png" for a in names}, 384, aligned=True
        ),
    }
    models = {
        "Target": truth,
        "Base": base,
        "Fine": Mesh.load(dest / "otter-fine-fit.glb"),
    }
    with (dest / "relight.csv").open("w") as file:
        writer = None
        for name, key, strength in [
            ("Base", None, 0),
            ("Fine", None, 0),
            ("Smooth", "native", 520),
            ("PNG", "png", 520),
            ("PNG-raw", "png", 0),
        ]:
            if key:
                vv = views[key]
                obj = solve(divide(base, mark(base, vv)), vv, steps=4, bending=strength)
                path = dest / f"{name}.glb"
                obj.save(path)
                models[name] = Mesh.load(path)
            obj = models[name]
            summary = summarize(obj, truth)
            state = topology(obj)
            for angle in ["front", 37, -40]:
                row = dict(
                    name=name,
                    angle=angle,
                    faces=len(obj.faces),
                    **state,
                    **summary,
                    **test(obj, angle),
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                print(
                    name,
                    angle,
                    *[
                        round(float(row[k]), 3)
                        for k in [
                            "iou",
                            "normal_deg",
                            "overall_mae",
                            "lines_mae",
                            "rough",
                            "line_corr",
                        ]
                    ],
                    flush=True,
                )
            file.flush()
    zoom = {
        k: Mesh((v.vertices - np.array([-0.07, 0.37, 0])) * 1.7, v.faces)
        for k, v in models.items()
    }
    plot("micro/relight.png", zoom, ["front", 37, -40])


if __name__ == "__main__":
    run()
