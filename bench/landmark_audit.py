"""Report local errors on the same foreground pixels. No named region enters construction."""

import csv

import numpy as np
from fixtures import photo
from model_audit import OUT, N
from weighted_audit import dest

from audit import plot
from viewsculpt import Mesh


def run():
    models = {
        "Target": Mesh.load(OUT / "otter/truth.glb"),
        "Legacy": Mesh.load(OUT / "otter/three.glb"),
    }
    for k, file in [
        ("3 views", "profiles/otter-observed"),
        ("5 views", "otter-policy"),
        ("Weighted", "otter-weighted-support"),
        ("4 depths", "subset/otter-both"),
    ]:
        models[k] = Mesh.load(dest / (file + ".glb"))
    results = {k: v.render("front", N) for k, v in models.items()}
    z0, n0 = results["Target"]
    common = np.logical_and.reduce([np.isfinite(z) for z, n in results.values()])
    y, x = np.indices((N, N))
    masks = {
        "eyes": (y >= 48) & (y < 64) & (x >= 62) & (x < 114),
        "muzzle": (y >= 60) & (y < 77) & (x >= 68) & (x < 110),
        "cheeks": (y >= 60) & (y < 78) & ((x < 68) | (x >= 110)),
        "foot-tail": (y >= 142) & (y < 170) & (x >= 116) & (x < 139),
        "scarf": (y >= 86) & (y < 117) & (x >= 65) & (x < 112),
    }
    with (dest / "landmarks.csv").open("w") as f:
        writer = None
        for name, (z, n) in results.items():
            if name == "Target":
                continue
            for part, roi in masks.items():
                valid = common & roi
                err = np.abs(z[valid] - z0[valid])
                cosine = np.sum(n[valid] * n0[valid], axis=1)
                angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
                d = np.abs(
                    np.asarray(photo(z, n))[valid, :3].astype(float)
                    - np.asarray(photo(z0, n0))[valid, :3]
                )
                row = dict(
                    method=name,
                    region=part,
                    count=valid.sum(),
                    coverage=valid.sum() / (np.isfinite(z0) & roi).sum(),
                    depth=err.mean(),
                    p95=np.percentile(err, 95),
                    normal=angle.mean(),
                    brightness=d.mean(),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                print(
                    name,
                    part,
                    *np.round(
                        [row[k] for k in ["depth", "p95", "normal", "brightness"]], 2
                    ),
                )
    # Re-render translated vertices at greater sampling density to inspect faces.
    zoom = {
        name: Mesh((obj.vertices - np.array([-0.08, 0.405, 0])) * 1.55, obj.faces)
        for name, obj in models.items()
    }
    plot("weighted/face.png", zoom, ["front", 37, -40], False)


if __name__ == "__main__":
    run()
