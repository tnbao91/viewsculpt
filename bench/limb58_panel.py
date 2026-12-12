"""Matched camera, single illumination and common error scale."""

import csv

import numpy as np
from general57 import Mesh
from limb58_run import out as root
from PIL import Image, ImageDraw, ImageFont


def show(group, out, mode="adaptive", n=224):
    im = Image.new("RGB", (n * 5, len(group) * n + 44), "#101b28")
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    for j, title in enumerate(
        ["Reference", "Previous .57", "Branch fit", "Previous error", "New error"]
    ):
        d.text(
            (j * n + 12, 9),
            title,
            font=font,
            fill=["#68dfbc", "#ffaf7f", "#bdadff", "#ffaf7f", "#bdadff"][j],
        )
    for i, (t, angle) in enumerate(group):
        path = root / t
        y = 44 + i * n
        for j, k in enumerate(["truth", "standard", mode]):
            m = Mesh.load(path / f"{k}.glb")
            z, v = m.render(angle, n)
            g = (
                50
                + 170 * np.maximum(0, v @ [-0.63, 0.48, 0.61])
                + 24 * np.clip(v[:, :, 2], 0, 1)
            )
            rgb = np.where(
                np.isfinite(z)[:, :, None],
                g[:, :, None] * [0.94, 0.98, 1],
                [16, 27, 40],
            )
            im.paste(Image.fromarray(rgb.clip(0, 255).astype("uint8")), (j * n, y))
            if not j:
                ref = z
                d.text((5, y), t, font=font)
                continue
            ok = np.isfinite(ref) & np.isfinite(z)
            err = np.zeros_like(z)
            err[ok] = abs(ref[ok] - z[ok]) * 192 / n
            heat = np.where(
                ok[:, :, None],
                [32, 53, 72] + np.minimum(err[:, :, None] / 8, 1) * [223, 115, -45],
                [16, 27, 40],
            )
            heat[np.isfinite(z) & ~np.isfinite(ref)] = [65, 215, 246]
            heat[np.isfinite(ref) & ~np.isfinite(z)] = [255, 53, 103]
            im.paste(Image.fromarray(heat.astype("uint8")), ((j + 2) * n, y))
            r = next(csv.DictReader((path / f"{k}-score.csv").open()))
            d.text(
                ((j + 2) * n + 6, y + n - 21),
                f"12 views   {float(r['novel_depth_mae']):.2f} px",
                font=font,
            )
    im.save(root / out)


if __name__ == "__main__":
    import sys

    show(
        [(t + "-256", a) for t in ["chair", "horse-up"] for a in [37, -45]],
        "compare.png",
        sys.argv[1],
        208,
    )
