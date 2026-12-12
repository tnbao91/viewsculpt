"""Measure baked light by rendering raw vertex colors against constant base color."""

import sys

import numpy as np
from pigment_cases import Mesh, images, out, photo, shape
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from viewsculpt.mesh import raster, rotation


def check(tag):
    obj = shape(tag)
    m = Mesh.load(out.parent / "arches/arches-spot.glb")
    o = Mesh.load(out.parent / "hermite/hermite-spot.glb")
    angles = [37, 65, 125, -45]
    chart = Image.new("RGB", (4 * 256, 3 * 282), "#182029")
    draw = ImageDraw.Draw(chart)
    font = ImageFont.load_default(size=15)
    rows = []
    for i, k in enumerate(angles):
        R = rotation(k)
        target = np.asarray(images(obj, tag, [k])[k])[:, :, :3].astype(float)
        z, g = obj.render(k, 192)
        flat = (
            target
            * 180.0
            / np.maximum(1, np.asarray(photo(z, g))[:, :, :3].mean(2, keepdims=True))
        )
        depth, a = raster(m.vertices @ R.T * 96, m.faces, m.colors.astype(float), 192)
        depth2, b = raster(o.vertices @ R.T * 96, o.faces, o.colors.astype(float), 192)
        ok = binary_erosion(
            np.isfinite(z) & np.isfinite(depth) & np.isfinite(depth2), iterations=2
        )
        rows.append([abs(c[ok] - flat[ok]).mean() for c in (a, b)])
        for j, (name, rgb, mask) in enumerate(
            [
                ("Reference", flat, np.isfinite(z)),
                ("audit.21", a, np.isfinite(depth)),
                ("audit.22", b, np.isfinite(depth2)),
            ]
        ):
            cell = Image.fromarray(
                np.where(mask[:, :, None], rgb, [24, 32, 41])
                .clip(0, 255)
                .astype("uint8")
            ).resize((256, 256))
            chart.paste(cell, (i * 256, j * 282 + 26))
            draw.text(
                (i * 256 + 10, j * 282 + 5), f"{name} / {k}", font=font, fill="white"
            )
    chart.save(out.parent / "hermite" / f"release/{tag}-unlit.png")
    print(tag, np.mean(rows, 0), np.round(rows, 2).tolist(), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        check(tag)
