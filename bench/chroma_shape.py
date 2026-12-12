"""Spot comparison in oblique views under changing light, without paint."""

import csv

import numpy as np
from pigment_cases import Mesh, out, shape
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import render, rotation

ref = shape("spot")
root = out.parent / "chroma"
dst = root / "release"
models = [
    ref,
    Mesh.load(out / "release/spot-unlit.glb"),
    Mesh.load(root / "spot-legacy.glb"),
]
angles = [
    (37, 0),
    (65, 0),
    (125, 0),
    (155, 0),
    (-135, 0),
    (-45, 0),
    (-129, 26),
    (35, -32),
    (100, -24),
    (155, 32),
]
rows = []
chart = Image.new("RGB", (4 * 260, 4 * 288), "#182029")
draw = ImageDraw.Draw(chart)
for yaw, elev in angles:
    R = Rotation.from_euler("x", elev, degrees=True).as_matrix() @ rotation(yaw)
    frames = [render(m.vertices * 192, m.faces, R, 384) for m in models]
    z, g = frames[0]
    mask = np.isfinite(z)
    views = []
    for name, (d, n) in zip(["Target", "audit.20", "audit.27"], frames):
        ok = np.isfinite(d)
        hit = mask & ok
        rgb = np.clip(
            55 + 190 * np.maximum(0, n @ np.array([-0.60, 0.60, 0.52915])), 0, 255
        )
        views.append(
            (
                name,
                np.where(
                    ok[:, :, None],
                    rgb[:, :, None] * np.array([0.93, 0.98, 1]),
                    [24, 32, 41],
                ),
            )
        )
        if name == "Target":
            continue
        error = np.degrees(np.arccos(np.clip((g[hit] * n[hit]).sum(1), -1, 1)))
        rows.append(
            dict(
                yaw=yaw,
                elevation=elev,
                model=name,
                missing=int((mask & ~ok).sum()),
                extra=int((ok & ~mask).sum()),
                iou=round(hit.sum() / (mask | ok).sum(), 6),
                depth_px384=round(abs(z[hit] - d[hit]).mean(), 4),
                normal_deg=round(error.mean(), 4),
            )
        )
    heat = np.zeros_like(n)
    heat[mask & ~ok] = [255, 50, 95]
    heat[ok & ~mask] = [0, 220, 255]
    heat[hit] = np.minimum(error[:, None] / 25, 1) * [255, 185, 45]
    views.append(("Normal / mask", heat))
    if (yaw, elev) not in [angles[i] for i in [0, 5, 6, 7]]:
        continue
    i = [0, 5, 6, 7].index(angles.index((yaw, elev)))
    for j, (label, rgb) in enumerate(views):
        chart.paste(
            Image.fromarray(rgb.clip(0, 255).astype("uint8")).resize((260, 260)),
            (260 * i, 288 * j + 28),
        )
        draw.text(
            (260 * i + 10, 288 * j + 6),
            f"{label}    {yaw}° / {elev}°",
            font=ImageFont.load_default(size=15),
        )
chart.save(dst / "shape.png")
with open(dst / "shape.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for name in ["audit.20", "audit.27"]:
    print(
        name,
        np.mean(
            [
                [r[k] for k in ["iou", "depth_px384", "normal_deg"]]
                for r in rows
                if r["model"] == name
            ],
            0,
        ),
    )
