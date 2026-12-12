"""Show paired mesh depth errors and omitted results explicitly."""

import numpy as np
from gamma56_eval import inputs
from gamma56_summary import dst, folder, new, old
from PIL import Image, ImageDraw, ImageFont

from viewsculpt import Mesh


def panel(ids, name):
    n = 210
    image = Image.new("RGB", (n * 6, 48 + n * len(ids)), "#0c1724")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)
    for j, label in enumerate(
        [
            "sRGB input",
            "Reference",
            "Linear assumption",
            "Auto",
            "Linear error",
            "Auto error",
        ]
    ):
        draw.text(
            (n * j + 9, 10),
            label,
            font=font,
            fill=["white", "#65daca", "#ffb170", "#c6afff", "#ffb170", "#c6afff"][j],
        )
    for i, idx in enumerate(ids):
        p = folder / str(idx)
        y = 48 + i * n
        src = Image.fromarray(inputs(p, "srgb")["front"]).resize((n, n))
        image.paste(src, (0, y), src.getchannel("A"))
        draw.text((6, y), f"#{idx}", font=font)
        for j, key in enumerate(["ref", "linear", "auto"]):
            if j and idx not in [None, old, new][j]:
                draw.text(
                    (n * (j + 1) + 8, y + 80), "Rejected", fill="#ff997a", font=font
                )
                continue
            m = Mesh.load(p / f"{key}.glb")
            points = m.vertices[m.faces].reshape(-1, 3)
            flat = Mesh(points, np.arange(len(points)).reshape(-1, 3))
            z, v = flat.render(-46, n)
            g = 58 + 175 * np.maximum(0, v @ [-0.61, 0.4, 0.68])
            mask = np.isfinite(z)
            rgb = np.where(
                mask[:, :, None], g[:, :, None] * [0.93, 0.98, 1], [12, 23, 36]
            )
            image.paste(Image.fromarray(rgb.astype("uint8")), ((j + 1) * n, y))
            if j == 0:
                ref = z
                continue
            inside = mask & np.isfinite(ref)
            diff = np.zeros_like(z)
            diff[inside] = abs(z[inside] - ref[inside]) * 192 / n
            rgb = np.where(
                inside[:, :, None],
                [34, 53, 72] + np.minimum(diff[:, :, None] / 4, 1) * [221, 106, -40],
                [12, 23, 36],
            )
            rgb[mask ^ np.isfinite(ref)] = [255, 54, 110]
            image.paste(Image.fromarray(rgb.astype("uint8")), ((j + 3) * n, y))
            val = float((old if j == 1 else new)[idx]["depth"])
            draw.text(
                ((j + 3) * n + 8, y + n - 22), f"12 views   {val:.3f} px", font=font
            )
    image.save(dst / name)


panel([55, 32, 2, 10], "compare.png")
