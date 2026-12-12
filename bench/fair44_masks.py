"""Paired silhouette residual maps for all five input cameras."""

import numpy as np
from fair44_region import Mesh, dst, model, tags
from PIL import Image, ImageDraw, ImageFont


def write():
    side = 192
    names = ["front", "left", "back", "right", "top"]
    im = Image.new("RGB", (5 * side + 124, len(tags) * side + 42), "#0a1520")
    dr = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=16)
    for j, name in enumerate(names):
        dr.text((124 + j * side + 60, 10), name.upper(), font=font)
    for i, tag in enumerate(tags):
        objs = [
            model(tag),
            Mesh.load(dst / f"{tag}-before.glb"),
            Mesh.load(dst / f"{tag}.glb"),
        ]
        y = i * side + 42
        dr.text((10, y + 76), tag.upper(), font=font, fill="#73dfcd")
        for j, name in enumerate(names):
            x = 124 + j * side
            gt, a, b = [np.isfinite(obj.render(name, 192)[0]) for obj in objs]
            img = np.full((side, side, 3), [16, 25, 35], dtype=np.uint8)
            img[gt] = [56, 74, 91]
            img[(gt != a) & (gt == b)] = [51, 255, 160]
            img[(gt == a) & (gt != b)] = [255, 73, 112]
            img[(gt != a) & (gt != b)] = [255, 179, 32]
            im.paste(Image.fromarray(img), (x, y))
            dr.text((x + 8, y + 4), f"{(gt != a).sum()} / {(gt != b).sum()}", font=font)
    im.save(dst / "masks.png")


if __name__ == "__main__":
    write()
