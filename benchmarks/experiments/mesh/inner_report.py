"""Audit reloaded release artifacts independently. Preserve per-case results as they finish."""

import csv
import sys

import hidden_gallery as gallery
import hidden_review as audit
import numpy as np
from hidden_score import Mesh, root
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import render, rotation

dst = root.parent / "local/release"
audit.dst = gallery.dst = dst


def inspect(tag):
    rows, views = audit.compare(tag)
    audit.save(rows, f"{tag}-distance.csv")
    audit.save(views, f"{tag}-views.csv")
    gallery.chart(tag)


def combine(tags):
    for metric in ("distance", "views"):
        rows = []
        for tag in tags:
            with open(dst / f"{tag}-{metric}.csv") as f:
                rows.extend(csv.DictReader(f))
        audit.save(rows, metric + ".csv")


def render_comparison(tags):
    w, h = 300, 248
    page = Image.new("RGB", (w * 4, 44 + len(tags) * h), "#121822")
    dr = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=16)
    for j, title in enumerate(
        ["Target", "Before", "After", "Normal error / silhouette"]
    ):
        dr.text((w * j + 8, 12), title, font=font)
    for row, tag in enumerate(tags):
        meshes = [
            audit.target(tag),
            Mesh.load(audit.baseline(tag)),
            Mesh.load(dst / f"{tag}.glb"),
        ]
        R = Rotation.from_euler("x", -32, degrees=True).as_matrix() @ rotation(35)
        frames = [render(m.vertices * 192, m.faces, R, 384) for m in meshes]
        gt = np.isfinite(frames[0][0])
        ok = np.isfinite(frames[-1][0])
        overlap = gt & ok
        heat = np.zeros((384, 384, 3))
        error = np.degrees(
            np.arccos(
                np.clip((frames[0][1][overlap] * frames[-1][1][overlap]).sum(1), -1, 1)
            )
        )
        heat[overlap] = np.minimum(1, error[:, None] / 24) * [250, 165, 47]
        heat[gt & ~ok] = [255, 35, 88]
        heat[ok & ~gt] = [0, 214, 255]
        for j in range(4):
            if j < 3:
                d, n = frames[j]
                light = 46 + 199 * np.maximum(0, n @ np.array([-0.57, 0.58, 0.58]))
                rgb = np.where(
                    np.isfinite(d)[:, :, None],
                    light[:, :, None] * [0.94, 0.98, 1],
                    [18, 24, 34],
                )
            else:
                rgb = heat
            tile = Image.fromarray(rgb.clip(0, 255).astype("uint8"))
            page.paste(tile.crop((43, 112, 341, 354)), (j * w, 44 + row * h))
        dr.text(
            (8, 44 + row * h),
            tag.upper(),
            font=font,
            fill="#80dfdb",
            stroke_width=2,
            stroke_fill="#121822",
        )
    page.save(dst / "compare.png")


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        combine(sys.argv[2:])
        render_comparison(["spot", "pads", "round", "ridge"])
    else:
        for tag in sys.argv[1:]:
            inspect(tag)
