"""Render fixed-scale depth differences and unmatched masks in oblique views."""

import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robust_full import Mesh, fixture, out
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import render, rotation


def draw(tags):
    page = Image.new("RGB", (1100, 58 + 225 * 2 * len(tags)), "#101923")
    dr = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=16)
    for j, label in enumerate(
        ["Target", "Audit.37", "Audit.38", "Error  /  37", "Error  /  38"]
    ):
        dr.text((9 + j * 220, 8), label, font=font, fill="white")
    dr.text(
        (9, 31),
        "Depth error  -  gold at 4 px    |    pink missing    |    cyan excess",
        font=font,
        fill="#b7cad7",
    )
    for i, tag in enumerate(tags):
        objs = [
            fixture(tag),
            Mesh.load(out / f"{tag}-before.glb"),
            Mesh.load(out / f"{tag}.glb"),
        ]
        outside = {"left": -62, "cone": 66, "twin": -152}.get(tag, 30)
        for k, (yaw, pitch) in enumerate([(29, 42), (outside, -12)]):
            y = 58 + 225 * (i * 2 + k)
            R = Rotation.from_euler("x", pitch, degrees=True).as_matrix() @ rotation(
                yaw
            )
            for j, m in enumerate(objs):
                d, N = render(m.vertices * 130, m.faces, R, 220)
                fg = np.isfinite(d)
                image = np.where(
                    fg[:, :, None],
                    (53 + 191 * np.maximum(0, N @ [-0.46, 0.59, 0.66]))[:, :, None]
                    * [0.94, 0.98, 1],
                    [16, 25, 35],
                )
                page.paste(Image.fromarray(image.astype("uint8")), (220 * j, y))
                if not j:
                    gt = d
                    mask = fg
                    continue
                keep = fg & mask
                heat = np.full((220, 220, 3), [16, 25, 35], dtype="uint8")
                heat[keep] = np.minimum(
                    1, abs(gt[keep] - d[keep])[:, None] * 96 / 130 / 4
                ) * [255, 176, 52]
                heat[mask & ~fg] = [255, 61, 111]
                heat[fg & ~mask] = [21, 209, 238]
                page.paste(Image.fromarray(heat), (220 * (j + 2), y))
            dr.text((9, y + 2), tag.upper(), font=font, fill="#73dfcd")
    page.save(out / "errors.png")


if __name__ == "__main__":
    draw(sys.argv[1:])
