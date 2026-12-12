"""Bottom and other camera views of the saved estimates. References only enter here."""

import numpy as np
from fixtures import OUT, photo
from model_audit import names
from PIL import Image, ImageDraw, ImageFont
from transfer_shapes import dest as transfer
from transfer_shapes import tags

from viewsculpt import Mesh, prepare
from viewsculpt.metrics import score

dest = transfer.parent / "underside"
dest.mkdir(exist_ok=True)
cases = (*tags, "robot", "otter")


def inputs(tag):
    folder = (OUT if tag == "otter" else transfer) / tag
    path = (
        transfer
        / "verified"
        / ("otter-exposure" if tag == "otter" else tag)
        / "candidate.glb"
    )
    return Mesh.load(path), prepare(
        {k: folder / (k + ".png") for k in names}, 192, aligned=True
    )


def truth(tag):
    return Mesh.load((OUT if tag == "otter" else transfer) / tag / "truth.glb")


def bottom(m, gt):
    z, n = gt.render("bottom", 192)
    d, p = m.render("bottom", 192)
    valid = np.isfinite(z) & np.isfinite(d)
    # Evaluate the intersection of the visible surfaces near the reference ground.
    low = valid & (z > z.max() - 13)
    delta = d[low] - z[low]
    angle = np.degrees(np.arccos(np.clip((n[low] * p[low]).sum(1), -1, 1)))
    data = score((z, n), (d, p))
    return dict(
        base_z=abs(delta).mean(),
        signed=delta.mean(),
        base_angle=angle.mean(),
        bottom_z=data["depth_mae"],
        bottom_angle=data["normal_deg"],
        base_coverage=low.sum() / (z > z.max() - 13).sum(),
    )


def chart(models, path):
    width = 252
    board = Image.new(
        "RGB", (len(models[cases[0]]) * width, len(cases) * (width + 26)), "#202730"
    )
    pen = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=16)
    for j, tag in enumerate(cases):
        for i, (name, m) in enumerate(models[tag].items()):
            x, y = i * width, j * (width + 26)
            layer = photo(*m.render("bottom", width))
            pen.text((x + 10, y + 3), f"{tag}  /  {name}", font=font)
            board.paste(layer, (x, y + 26), layer)
    board.save(dest / path)


if __name__ == "__main__":
    models = {}
    for tag in cases:
        m, views = inputs(tag)
        gt = truth(tag)
        print(tag, {k: round(float(a), 3) for k, a in bottom(m, gt).items()})
        models[tag] = {"target": gt, "prior": m}
        for v in views[:2]:
            a = np.max(np.where(v.mask, np.arange(192)[:, None], -1), axis=0)
            print(
                v.name,
                [(i, int(a[i])) for i in range(0, 192, 6) if a[i] >= a.max() - 16],
            )
    chart(models, "before.png")
