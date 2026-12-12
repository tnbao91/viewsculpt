"""Face-normal audit. Keep the original cameras and vertex positions."""

import csv

import numpy as np
from arms72_data import Mesh, root
from PIL import Image, ImageDraw, ImageFont
from transfer_review import samples

from viewsculpt.metrics import score


def flat(m):
    return Mesh(m.vertices[m.faces.ravel()], np.arange(m.faces.size).reshape(-1, 3))


cases = ["Stand-base", "Twin-base", "Pin-base", "Rail-base", "Radio", "Clock-base"]
n = 191
im = Image.new("RGB", (4 * n, len(cases) * n + 34), "#101b28")
draw = ImageDraw.Draw(im)
font = ImageFont.load_default(size=15)
for i, s in enumerate(["Input", "Reference", "Audit .72", "Plane trial"]):
    draw.text((i * n + 10, 7), s, font=font)
rows = []
for j, t in enumerate(cases):
    y = j * n + 34
    p = root / t
    img = Image.open(p / "front.png").resize((n, n))
    im.paste(img, (0, y), img.getchannel("A"))
    draw.text((4, y + 2), t.split("-")[0], font=font)
    for i, k in enumerate(["truth", "final", "planes"]):
        if not (p / (k + ".glb")).exists():
            continue
        m = flat(Mesh.load(p / (k + ".glb")))
        z, g = Mesh(m.vertices * 0.87, m.faces).render(33, n * 2)
        lum = 45 + 190 * np.clip(g @ [-0.74, 0.5, 0.45], 0, 1)
        rgb = np.where(
            np.isfinite(z[..., None]), lum[..., None] * [0.94, 0.98, 1], [16, 27, 40]
        )
        im.paste(
            Image.fromarray(rgb.astype("uint8")).resize(
                (n, n), Image.Resampling.LANCZOS
            ),
            ((i + 1) * n, y),
        )
        obs = list(samples(m))[5:]
        if i == 0:
            ref = obs
            continue
        scores = [score(a, b) for (_, a), (_, b) in zip(ref, obs)]
        row = dict(
            tag=t,
            mode=k,
            **{
                key: np.mean([v[key] for v in scores])
                for key in ("depth_mae", "normal_deg", "iou")
            },
        )
        rows.append(row)
        print(t, k, np.round(list(row.values())[2:], 4), flush=True)
im.save(root / "release/planes.png")
with (root / "release/planes.csv").open("w") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
