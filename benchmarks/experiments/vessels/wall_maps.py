"""Inspect the exposed tube and joint from an oblique view in the handle frame."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from wall_review import Mesh, fixture, out

from viewsculpt.mesh import render, rotation


def draw():
    W, H = 200, 300
    page = Image.new("RGB", (W * 5, 6 * H + 58), "#101923")
    dr = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=16)
    for j, label in enumerate(
        ["Target", "Audit.40", "Audit.41", "Error  /  40", "Error  /  41"]
    ):
        dr.text((9 + j * W, 9), label, font=font, fill="white")
    dr.text(
        (9, 32),
        "Depth error   /   gold at 2 px     ·     pink missing     ·     cyan excess",
        font=font,
        fill="#b7cad7",
    )
    for i, (tag, angle) in enumerate(
        [
            ("jug", 0),
            ("case", 153),
            ("back", -54),
            ("short", 121),
            ("groove", 153),
            ("ridge", 153),
        ]
    ):
        center = np.array(
            [0.119, 0, -0.061]
            if tag in ("case", "short", "groove", "ridge")
            else [-0.163, 0, 0.043]
        )
        R = Rotation.from_euler("x", -9, degrees=True).as_matrix() @ rotation(
            32 - angle
        )
        y = 58 + i * H
        for j, m in enumerate(
            [
                fixture(tag),
                Mesh.load(out / f"{tag}-before.glb"),
                Mesh.load(out / f"{tag}.glb"),
            ]
        ):
            v = (m.vertices - center) @ R.T
            v[:, 0] -= 0.43 if tag != "jug" else 0.50
            d, N = render(v * 310, m.faces, np.eye(3), H)
            d, N = d[:, 50:-50], N[:, 50:-50]
            fg = np.isfinite(d)
            light = 56 + 188 * np.maximum(0, N @ [-0.51, 0.58, 0.63])
            img = np.where(
                fg[:, :, None], light[:, :, None] * [0.91, 0.98, 1], [16, 25, 35]
            )
            page.paste(Image.fromarray(img.astype("uint8")), (j * W, y))
            if j == 0:
                ref, mask = d, fg
                continue
            keep = mask & fg
            heat = np.full((H, W, 3), [16, 25, 35], dtype="uint8")
            heat[keep] = np.minimum(
                1, abs(ref[keep] - d[keep])[:, None] * 96 / 310 / 2
            ) * [255, 176, 52]
            heat[mask & ~fg] = [255, 61, 111]
            heat[fg & ~mask] = [21, 209, 238]
            page.paste(Image.fromarray(heat), ((j + 2) * W, y))
        dr.rectangle((1, y, 72, y + 23), fill="#101923")
        dr.text((7, y + 3), tag.upper(), font=font, fill="#73dfcd")
        dr.line([(0, y + H - 1), (5 * W, y + H - 1)], fill="#485567")
    page.save(out / "compare.png")


if __name__ == "__main__":
    draw()
