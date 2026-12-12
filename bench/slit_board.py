"""Illustrate why coverage alone cannot decide where to open the loop."""

import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from slit_cases import Mesh, dest, root, scene

from viewsculpt import prepare
from viewsculpt.sweep import illumination


def run():
    tags = ["gap", "paint", "shadow", "ink", "red", "plain"]
    with (dest / "cases.csv").open() as file:
        states = {
            r["kind"]: r["euler"]
            for r in csv.DictReader(file)
            if r["angle"] == "0" and r["aa"] == "1"
        }
    board = Image.new("RGB", (948, 176 * len(tags) + 50), "#19222f")
    d = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    for j, txt in enumerate(["Input", "Front", "Left", "Back", "Right", "Top"]):
        d.text((15 + j * 155, 14), txt, font=font, fill="white")
    for i, k in enumerate(tags):
        obj, images = scene(k, 0)
        m = Mesh.load(root / "probe" / f"{k}-0.glb")
        vs = prepare(images, 192, aligned=True)
        data, _, (lit, dark) = illumination(m, vs)
        top = 45 + 176 * i
        d.text((15, top + 30), k, font=font, fill="white")
        d.text(
            (15, top + 77),
            {"2": "Open", "0": "Closed", "": "Rejected"}[states[k]],
            font=small,
            fill="#71dfbe" if states[k] else "#f8c789",
        )
        for j, (v, (_, img, mask)) in enumerate(zip(vs, data, strict=True)):
            x = 165 + j * 155
            z, p = m.render(v.name, 192)
            sample = images[v.name]
            pix = np.array(sample[..., :3])
            pix[~v.mask] = [29, 39, 51]
            control = np.array(images[v.name][..., :3])
            target = scene_cache[v.name][..., :3]
            weights = np.abs(control.astype(float) - target).max(2)
            y0, x0 = (
                np.unravel_index(np.argmax(weights), weights.shape)
                if k == "gap"
                else positions[v.name]
            )
            if k == "gap":
                positions[v.name] = (y0, x0)
            crop = (max(0, x0 - 15), max(0, y0 - 15), x0 + 15, y0 + 15)
            board.paste(
                Image.fromarray(pix)
                .crop(crop)
                .resize((137, 137), Image.Resampling.NEAREST),
                (x, top),
            )
            delta = img - np.maximum(p @ lit[:3] + lit[3], p @ dark[:3] + dark[3])
            valid = mask & np.isfinite(z)
            a = int(((delta > 20) & valid).sum())
            b = int(((delta < -20) & valid).sum())
            d.text((x + 4, top + 142), f"+{a}  /  -{b} px", font=small, fill="#e4ebf1")
    board.save(dest / "controls.png")


if __name__ == "__main__":
    _, scene_cache = scene("plain", 0)
    positions = {}
    run()
