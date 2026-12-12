"""Independent profile, orientation, light, anti-aliasing and open-loop controls."""

import csv

import numpy as np
import trimesh
from arch_fixture import names
from freeform import reference
from PIL import Image
from scipy.spatial.transform import Rotation
from tube_cases import Mesh, dest, plot, review, samples, verify
from warp_objects import mug

import viewsculpt


def shape(tag):
    if tag in ["rocker-arm", "fandisk", "cow", "armadillo"]:
        return reference(tag)
    if tag == "cup":
        return mug()
    if tag == "frame":
        box = trimesh.creation.box
        t = trimesh.boolean.difference(
            [box([1.4, 1.22, 0.23]), box([1, 0.82, 0.6])], engine="manifold"
        )
    else:
        t = trimesh.creation.torus(
            major_radius=0.57, minor_radius=0.088, major_sections=180, minor_sections=48
        )
        x, y, z = t.vertices.T.copy()
        a = np.arctan2(y, x)
        if tag == "wave":
            t.vertices[:, 2] += 0.09 * np.cos(3 * a)
        if tag == "petal":
            t.vertices[:, 0] += 0.08 * np.sin(3 * a) * np.cos(a)
            t.vertices[:, 1] += 0.08 * np.sin(3 * a) * np.sin(a)
        if tag == "taper":
            path = 0.57 * np.column_stack([np.cos(a), np.sin(a), np.zeros(len(a))])
            t.vertices = (
                path + (t.vertices - path) * (1 + 0.22 * np.cos(2 * a))[:, None]
            )
        if tag in ("cut", "slit"):
            cutter = trimesh.creation.box(
                [0.4, 0.16 if tag == "cut" else 0.036, 0.5]
            ).apply_translation([0.56, 0, 0])
            t = trimesh.boolean.difference([t, cutter], engine="manifold")
        if tag == "flat":
            t.vertices[:, 2] *= 0.38
    return Mesh(
        Rotation.from_euler("xyz", [-39, 21, 53], degrees=True).apply(t.vertices),
        np.asarray(t.faces),
    )


def inputs(obj):
    out = {}
    for k in names:
        z, p = obj.render(k, 384)
        c = 65 + 136 * np.maximum(0, p @ np.array([0.46, 0.53, 0.71])) + 13 * p[:, :, 2]
        out[k] = Image.fromarray(
            np.dstack([c, c, c, np.isfinite(z) * 255]).astype("uint8")
        ).resize((192, 192), Image.Resampling.BOX)
    return out


def run():
    rows = []
    for tag in [
        "ring",
        "wave",
        "petal",
        "taper",
        "cut",
        "slit",
        "flat",
        "frame",
        "cup",
        "rocker-arm",
        "fandisk",
        "cow",
        "armadillo",
    ]:
        obj = shape(tag)
        data = inputs(obj)
        t = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
        row = dict(
            tag=tag,
            truth_euler=int(t.euler_number),
            output_euler="",
            iou="",
            depth="",
            normal="",
            reason="",
        )
        rows.append(row)
        try:
            r = viewsculpt.reconstruct(
                data, size=192, aligned=True, fusion="sweep", model=None
            )
            m = Mesh.load(r.save(dest / f"probe-{tag}.glb"))
            e = verify(m, None)
            a = review(m, dict(samples(obj)))
            row.update(output_euler=e["euler"], iou=a[0], depth=a[1], normal=a[2])
            plot(
                f"tubes/release/probe-{tag}.png",
                {"Reference": obj, "Sweep": m},
                ["front", "left", "top", 37, -45],
                True,
            )
        except ValueError as exc:
            row["reason"] = str(exc)
        print(row, flush=True)
    with (dest / "holdout.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run()
