"""Compare held-out silhouettes and surface direction errors at a common camera."""

import numpy as np
from fixtures import photo
from lamp_data import names, root, truth
from PIL import Image, ImageDraw, ImageFont
from under_eval import cases

from viewsculpt import Mesh


def draw():
    w = 280
    board = Image.new("RGB", (5 * w, len(cases) * (w + 26)), "#1c222c")
    pen = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=16)
    inputs = Image.new("RGB", (5 * 192, len(cases) * 216), "#1c222c")
    text = ImageDraw.Draw(inputs)
    for j, tag in enumerate(cases):
        folder = root / "drift" / tag
        for i, k in enumerate(names):
            im = Image.open(folder / (k + ".png"))
            inputs.paste(im, (192 * i, j * 216 + 24), im)
            text.text((192 * i + 5, j * 216 + 4), f"{tag} / {k}", font=font)
        z, n = truth(tag).render(37, w)
        target = np.isfinite(z)
        layers = [(tag + " / Target", photo(z, n))]
        for method in ["prior", "auto"]:
            m = Mesh.load(folder / method / "candidate.glb")
            d, p = m.render(37, w)
            mask = np.isfinite(d)
            a = np.full((w, w, 3), [22, 29, 39], dtype=np.uint8)
            a[mask & target] = [182, 188, 197]
            a[mask & ~target] = [18, 211, 255]
            a[target & ~mask] = [255, 45, 64]
            layers.append((method + " / Mask", Image.fromarray(a).convert("RGBA")))
            error = np.rad2deg(np.arccos(np.clip((p * n).sum(2), -1, 1)))
            intensity = np.clip(error / 30, 0, 1)
            a[mask & target] = (
                np.array([39, 57, 81]) + intensity[..., None] * [216, 103, -29]
            )[mask & target]
            layers.append(
                (method + " / Normal 0-30 deg", Image.fromarray(a).convert("RGBA"))
            )
        for i, (title, img) in enumerate(layers):
            y = j * (w + 26)
            pen.text((i * w + 5, y + 4), title, font=font)
            board.paste(img, (i * w, y + 26), img)
    inputs.save(root / "drift/inputs.png")
    board.save(root / "drift/errors.png")


if __name__ == "__main__":
    draw()
