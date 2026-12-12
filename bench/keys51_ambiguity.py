"""Two other valid relief depths for the same five orthographic views."""

import numpy as np
from body_build import verify
from keys51_run import dst, images, names, root, truth
from PIL import Image, ImageDraw, ImageFont
from transfer_review import samples

from viewsculpt import Mesh
from viewsculpt.metrics import score


def render(m, k, size):
    z, p = m.render(k, size)
    gray = 70 + 125 * np.maximum(p @ [-0.6, 0.47, 0.64], 0) + 20 * p[:, :, 2]
    return np.dstack([gray[:, :, None] * [1.03, 1, 0.97], np.isfinite(z) * 255]).astype(
        "uint8"
    )


def variant(a, offset):
    x, y, z = (a.vertices * 96).T
    region = (abs(x + 11) < 54) & (abs(y - 4) < 38) & (z > 0) & (z < 17.5)
    q = a.vertices.copy()
    q[region, 2] += offset / 96
    path = root / "wide" / f"alt-{14 - offset}.glb"
    Mesh(q, a.faces).save(path)
    return Mesh.load(path)


a = truth("wide")
targets = [variant(a, 5), a, variant(a, -4)]
models = [Mesh.load(dst / f"wide{s}.glb") for s in ("-before", "")]
obs = [dict(samples(m)) for m in models]
im = Image.new("RGB", (3 * 320, 365), "#0d1722")
for i, (m, depth) in enumerate(zip(targets, [9, 14, 18])):
    print(depth, verify(m, 2))
    mismatch = [
        (render(m, k, 192) != np.asarray(Image.open(images("wide")[k]))).any(2).sum()
        for k in names
    ]
    print(
        "input PNG",
        np.array(mismatch),
        "rerender",
        np.array(
            [(render(m, k, 192) != render(a, k, 192)).any(2).sum() for k in names]
        ),
    )
    print("45 deg", (render(m, 45, 192) != render(a, 45, 192)).any(2).sum())
    ref = dict(samples(m))
    print(
        "novel MAE",
        [
            np.mean(
                [
                    score(ref[k], v)["depth_mae"]
                    for k, v in pred.items()
                    if k not in names
                ]
            )
            for pred in obs
        ],
    )
    img = Image.fromarray(render(m, 55, 320))
    im.paste(img, (i * 320, 45), img)
    ImageDraw.Draw(im).text(
        (i * 320 + 20, 10),
        f"{depth} px",
        font=ImageFont.load_default(size=23),
        fill="#70ddcf",
    )
im.save(dst / "ambiguous.png")
