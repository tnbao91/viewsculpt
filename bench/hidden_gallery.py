"""Heat maps at fixed ground-truth surface points. Units are input pixels."""

import sys

import numpy as np
from hidden_review import Mesh, baseline, dst, target
from hidden_score import distances, visible
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import render, rotation


def chart(tag):
    ref = target(tag)
    a = Mesh.load(baseline(tag))
    b = Mesh.load(dst / f"{tag}.glb")
    w, h = 300, 242
    page = Image.new("RGB", (w * 4, h * 4 + 50), "#131b25")
    dr = ImageDraw.Draw(page)
    title = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    dr.text((10, 10), tag.upper() + "   /   INNER SURFACES", font=title)
    dr.text((318, 12), "Hidden error   0 to 2 px", font=small)
    dr.text((590, 12), "Closer to target", fill="#5ee3c4", font=small)
    dr.text((753, 12), "Further from target", fill="#ff6278", font=small)
    dr.text((945, 12), "Gray = observed surface", font=small)
    for row, (yaw, pitch) in enumerate([(35, -32), (-53, -45), (0, -90), (135, -60)]):
        R = Rotation.from_euler("x", pitch, degrees=True).as_matrix() @ rotation(yaw)
        size = 384
        d, N = render(ref.vertices * size / 2, ref.faces, R, size)
        mask = np.isfinite(d)
        y, x = np.where(mask)
        p = np.stack([x - 191.5, 191.5 - y, d[mask]], 1) @ R / 192
        seen = visible(ref, p)
        gray = (55 + 160 * np.maximum(0, N[mask] @ np.array([-0.5, 0.5, 0.707])))[
            :, None
        ]
        col = gray * np.array([0.91, 0.95, 1])
        old, new = [distances(obj, p[~seen]) for obj in (a, b)]
        diff = np.clip(new - old, -1, 1)
        imgs = [col]
        for err in [old, new]:
            c = col * 0.36
            c[~seen] = np.stack(
                [
                    np.interp(err, [0, 1, 2], q)
                    for q in [[26, 249, 255], [68, 180, 42], [111, 43, 42]]
                ],
                1,
            )
            imgs.append(c)
        c = col * 0.36
        c[~seen] = (
            [22, 32, 48]
            + np.maximum(0, -diff[:, None]) * [65, 195, 147]
            + np.maximum(0, diff[:, None]) * [233, 48, 69]
        )
        imgs.append(c)
        # Use the same crop for every method.
        cy = int(np.median(y[~seen]))
        cx = int(np.median(x[~seen]))
        cy = np.clip(cy, 106, 278)
        cx = np.clip(cx, 149, 235)
        for j, (label, rgb) in enumerate(
            zip(
                [f"Target    {yaw}° / {pitch}°", "Before", "After", "Change   ±1 px"],
                imgs,
            )
        ):
            tile = np.zeros((size, size, 3), np.uint8)
            tile[:] = [19, 27, 37]
            tile[mask] = np.clip(rgb, 0, 255).astype("uint8")
            page.paste(
                Image.fromarray(tile[cy - 106 : cy + 106, cx - 149 : cx + 149]),
                (j * w, 50 + row * h + 26),
            )
            dr.text((j * w + 9, 50 + row * h + 3), label, font=small, fill="#f0f4fe")
    page.save(dst / f"{tag}.png")


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        chart(tag)
