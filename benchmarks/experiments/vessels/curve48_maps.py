"""Render paired zooms of both junctions and whole-object views."""

import sys

import numpy as np
from curve48_case import Mesh, dst, model, setup, tags
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import normals, render, rotation

size = 256


def load(tag):
    objs = [
        model(tag),
        Mesh.load(dst / f"{tag}-before.glb"),
        Mesh.load(dst / f"{tag}.glb"),
    ]
    return [(o, normals(o.vertices, o.faces)) for o in objs]


def tiles(tag, objs, view, part):
    cx, cz, angle, r, h, b, w = setup(tag)
    center = np.zeros(3)
    scale = size / 2
    if part:
        a = np.deg2rad(angle)
        delta = {"loop": -0.037, "offset": 0.052}.get(tag, 0)
        center = [
            cx + r * np.cos(a) - delta * np.sin(a),
            h + b * part,
            cz + r * np.sin(a) + delta * np.cos(a),
        ]
        scale = size / (5.5 * w)
    R = Rotation.from_euler(
        "x", part * 9 if part else 10, degrees=True
    ).as_matrix() @ rotation(view - angle)
    result = []
    for j, (m, N) in enumerate(objs):
        d, n = render((m.vertices - center) * scale, m.faces, R, size, N)
        fg = np.isfinite(d)
        light = 47 + 194 * np.maximum(0, n @ [-0.53, 0.57, 0.626])
        rgb = np.where(
            fg[:, :, None], light[:, :, None] * [0.93, 0.98, 1], [16, 25, 35]
        )
        result.append(Image.fromarray(rgb.astype("uint8")))
        if not j:
            mask, ref = fg, n
            continue
        ok = mask & fg
        heat = np.full((size, size, 3), [16, 25, 35], dtype="uint8")
        err = np.degrees(np.arccos(np.clip((ref[ok] * n[ok]).sum(1), -1, 1)))
        heat[ok] = np.minimum(1, err[:, None] / 20) * [255, 176, 52]
        heat[mask & ~fg] = [255, 61, 111]
        heat[fg & ~mask] = [21, 209, 238]
        result.append(Image.fromarray(heat))
    return [result[k] for k in [0, 1, 3, 2, 4]]


def frames(tag):
    objs = load(tag)
    page = Image.new("RGB", (size * 5, size * 3 * 11))
    for k, part in enumerate((0, 1, -1)):
        for i in range(11):
            for j, img in enumerate(tiles(tag, objs, 10 + 5 * i, part)):
                page.paste(img, (j * size, (k * 11 + i) * size))
    page.save(dst / f"{tag}.webp", lossless=True, method=2)
    print(tag, flush=True)


def draw(rows, name):
    page = Image.new("RGB", (5 * size, len(rows) * size + 60), "#101923")
    dr = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=18)
    for j, label in enumerate(
        ["Target", "Audit.47", "Audit.48", "Error  /  47", "Error  /  48"]
    ):
        dr.text((j * size + 10, 8), label, font=font, fill="white")
    dr.text(
        (10, 33),
        "Normal error   /   gold at 20 degrees     ·     pink missing     ·     cyan excess",
        font=font,
        fill="#adc9de",
    )
    for i, (tag, part) in enumerate(rows):
        y = 60 + i * size
        for j, img in enumerate(tiles(tag, load(tag), 37, part)):
            page.paste(img, (j * size, y))
        title = tag.upper() + ("  /  TOP" if part == 1 else "  /  LOW" if part else "")
        dr.rectangle(
            (0, y, dr.textlength(title, font=font) + 14, y + 26), fill="#101923"
        )
        dr.text((6, y + 3), title, font=font, fill="#73dfcd")
        dr.line((0, y + size - 1, 5 * size, y + size - 1), fill="#465678")
    page.save(dst / name)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for tag in sys.argv[1:]:
            frames(tag)
    else:
        draw(
            [
                ("wave", 1),
                ("wave", -1),
                ("reverse", 1),
                ("twist", -1),
                ("ripple", 1),
                ("lean", -1),
            ],
            "normals.png",
        )
        draw([(tag, 0) for tag in tags], "compare.png")
