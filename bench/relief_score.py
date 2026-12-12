"""Use reference 3D coordinates to isolate the visible features for scoring only."""

import numpy as np
from fixtures import photo
from lamp_data import truth
from PIL import Image, ImageDraw, ImageFont
from relief_probe import dest, inputs

from viewsculpt import Mesh
from viewsculpt.mesh import normals, render, rotation

angles = [-55, -35, -20, 20, 35, 55]


def images(m, yaws=angles, size=384):
    v = m.vertices * (size / 2)
    n = normals(v, m.faces)
    for a in yaws:
        yield render(v, m.faces, rotation(a), size, n)


def targets(m, features, size=384):
    y, x = np.indices((size, size))
    mid = (size - 1) / 2
    refs = []
    for angle, (z, n) in zip(angles, images(m, angles, size), strict=True):
        p = (
            np.stack([x - mid, mid - y, np.where(np.isfinite(z), z, -1e4)], 2)
            @ rotation(angle)
            * (192 / size)
        )
        regions = {}
        for key, items in features.items():
            mask = np.zeros_like(z, bool)
            for center, r in items:
                mask |= abs(np.linalg.norm((p - center) / r, axis=-1) - 1) < 0.004
            regions[key] = mask
        refs.append((z, n, regions))
    return refs


def measure(m, refs):
    rows = []
    for angle, (z, n, regions), (d, p) in zip(angles, refs, images(m), strict=True):
        for name, mask in regions.items():
            good = mask & np.isfinite(d)
            if not good.any():
                continue
            delta = abs(d[good] - z[good]) * 0.5
            deg = np.rad2deg(np.arccos(np.clip((p[good] * n[good]).sum(1), -1, 1)))
            rows.append(
                dict(
                    angle=angle,
                    region=name,
                    total=int(mask.sum()),
                    hits=int(good.sum()),
                    depth=delta.mean(),
                    normal=deg.mean(),
                )
            )
    return rows


def aggregate(rows):
    for region in sorted({r["region"] for r in rows}):
        data = [r for r in rows if r["region"] == region]
        yield (
            region,
            [
                round(
                    np.average([r[k] for r in data], weights=[r["hits"] for r in data]),
                    3,
                )
                for k in ("depth", "normal")
            ],
        )


def board(rows, path, center=(5, 34, 39), yaws=(0, 35, -45)):
    w, h = 322, 232
    out = Image.new("RGB", (len(rows) * w, (h + 25) * len(yaws)), "#202630")
    pen = ImageDraw.Draw(out)
    for i, (key, m) in enumerate(rows.items()):
        for j, (a, p) in enumerate(zip(yaws, images(m, yaws, 768), strict=True)):
            cx, cy, _ = rotation(a) @ center
            left = round(384 + 4 * cx - w / 2)
            top = round(384 - 4 * cy - h / 2)
            im = photo(*p).crop((left, top, left + w, top + h))
            y = j * (h + 25)
            pen.text(
                (i * w + 6, y + 3), f"{key} / {a}", font=ImageFont.load_default(size=16)
            )
            out.paste(im, (i * w, y + 24), im)
    out.save(path)


cub = {
    "eyes": [([5 + s * 17, 39, 39], [6, 6, 5]) for s in (-1, 1)],
    "nose": [([5, 28, 47], [7, 5, 4])],
    "muzzle": [([5, 22, 39], [17, 12, 9])],
    "head": [([5, 35, 4], [48, 39, 38])],
}
if __name__ == "__main__":
    d = dest / "side/cub"
    models = {"target": truth("cub"), "prior": inputs(step="candidate")[0]}
    refs = targets(models["target"], cub)
    for path in sorted(d.glob("*.glb")):
        models[path.stem] = Mesh.load(path)
    for k, m in models.items():
        print(k, dict(aggregate(measure(m, refs))))
    board(
        {k: models[k] for k in ["target", "prior", "union3", "medium3", "trial"]},
        dest / "ablate.png",
    )
