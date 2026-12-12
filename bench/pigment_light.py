"""Measure baked light by rendering raw vertex colors against constant base color."""

import sys
from dataclasses import replace

import numpy as np
from pigment_cases import Mesh, images, out, photo, shape
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from viewsculpt import prepare
from viewsculpt.mesh import raster, rotation
from viewsculpt.pigment import relative_views, separate
from viewsculpt.refine import paint


def intrinsic(m, original, geometry):
    sources = relative_views(original, geometry)
    return paint(m.vertices * 96, m.faces, sources)


def check(tag):
    obj = shape(tag)
    views = prepare(images(obj, tag), 192, aligned=True)
    geo, report = separate(views)
    assert report["changed"] > 0
    m = Mesh.load(out / f"pigment-{tag}.glb")
    path = out / f"release/{tag}-unlit.glb"
    replace(m, colors=intrinsic(m, views, geo)).save(path)
    o = Mesh.load(path)
    assert np.array_equal(m.vertices, o.vertices) and np.array_equal(m.faces, o.faces)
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
        _, b = raster(o.vertices @ R.T * 96, o.faces, o.colors.astype(float), 192)
        ok = binary_erosion(np.isfinite(z) & np.isfinite(depth), iterations=2)
        rows.append([abs(c[ok] - flat[ok]).mean() for c in (a, b)])
        for j, (name, rgb, mask) in enumerate(
            [
                ("Reference", flat, np.isfinite(z)),
                ("Original", a, np.isfinite(depth)),
                ("Relative color", b, np.isfinite(depth)),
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
    chart.save(out / f"release/{tag}-unlit.png")
    print(tag, np.mean(rows, 0), np.round(rows, 2).tolist(), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        check(tag)
