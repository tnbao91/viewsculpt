"""Projected directional shadows, evaluated only after the meshes are frozen."""

import csv
import sys

import numpy as np
from edge49_review import save
from PIL import Image, ImageDraw, ImageFont
from rib54_local import cases
from rib54_panel import meshes
from rib54_run import dst, root

from viewsculpt.mesh import render, rotation


def shadow(m, view, rect, azimuth, elevation):
    a, b, c, d = rect
    R = rotation(view)
    depth, n = m.render(view, 192)
    y, x = np.mgrid[c:d, a:b]
    z = depth[y, x]
    assert np.isfinite(z).all()
    pos = np.stack([x - 95.5, 95.5 - y, z], axis=2)
    u, v = np.deg2rad([azimuth, elevation])
    direction = np.array([np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)])
    side = np.array([-np.sin(u), np.cos(u), 0.0])
    cam = np.stack([side, np.cross(direction, side), direction])
    scale = 3
    light, _ = render(m.vertices * 96 * scale, m.faces, cam @ R, 192 * scale)
    proj = pos @ cam.T * scale
    col = np.rint(proj[:, :, 0] + 287.5).astype(int)
    row = np.rint(287.5 - proj[:, :, 1]).astype(int)
    assert min(row.min(), col.min()) >= 0 and max(row.max(), col.max()) < 576
    blocked = light[row, col] - proj[:, :, 2] > scale * 0.75
    shade = 44 + 195 * (~blocked) * np.clip(n[y, x] @ direction, 0, 1)
    return blocked, shade


def run(t):
    view, rect, axis, count = cases[t]
    shapes = meshes(t)
    rows = []
    for angle in [20, 110, 200, 290]:
        for el in [28, 47]:
            result = [shadow(m, view, rect, angle, el) for m in shapes]
            masks = [item[0][5:-5, 5:-5] for item in result]
            errors = [(masks[0] ^ u).mean() for u in masks[1:]]
            rows.append(
                dict(
                    tag=t,
                    azimuth=angle,
                    elevation=el,
                    before=errors[0],
                    after=errors[1],
                )
            )
            if angle == (110 if axis else 20) and el == 47:
                np.save(root / f"{t}-shade.npy", np.array([g for _, g in result]))
    save(root / f"{t}-shadow.csv", rows)
    print(
        t,
        np.round([np.mean([r[k] for r in rows]) for k in ["before", "after"]], 4),
        flush=True,
    )


def summary():
    rows = []
    for t in cases:
        rows.extend(csv.DictReader((root / f"{t}-shadow.csv").open()))
    save(dst / "shadows.csv", rows)
    x = np.array([[float(r[k]) for k in ("before", "after")] for r in rows])
    print(
        "shadow",
        len(rows),
        x.mean(0),
        np.sum(x[:, 0] > x[:, 1]),
        np.sum(x[:, 0] < x[:, 1]),
    )
    names = ["bin", "blur-bin", "pair", "triple", "softbar"]
    sheet = Image.new("RGB", (990, len(names) * 288 + 44), "#0d1722")
    font = ImageFont.load_default(size=19)
    draw = ImageDraw.Draw(sheet)
    for j, label in enumerate(["Reference", "Audit.53", "Audit.54"]):
        draw.text(
            (330 * j + 15, 12),
            label,
            font=font,
            fill=["#53e3cc", "#ff9e67", "#beabff"][j],
        )
    for i, t in enumerate(names):
        for j, g in enumerate(np.load(root / f"{t}-shade.npy")):
            tile = Image.fromarray(
                (g[:, :, None] * [0.93, 0.98, 1]).astype("uint8")
            ).resize((g.shape[1] * 3, g.shape[0] * 3), Image.Resampling.NEAREST)
            sheet.paste(tile, (330 * j + 12, 44 + i * 288 + 27))
        draw.text((12, 44 + i * 288), t, font=font, fill="#99d5ff")
    sheet.save(dst / "shadows.png")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        for t in sys.argv[1:]:
            run(t)
