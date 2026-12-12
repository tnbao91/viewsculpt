"""Exact one-pixel errors at the reconstruction resolution."""

import sys

import numpy as np
from arch_cases import folder
from arch_fixture import names
from freeform import Mesh, reference
from hermite_cases import out
from PIL import Image, ImageDraw, ImageFont


def masks(tag):
    ref = reference(tag)
    old = Mesh.load((folder if tag == "spot" else out) / f"arches-{tag}.glb")
    new = Mesh.load(out / f"hermite-{tag}.glb")
    chart = Image.new("RGB", (1200, 570), "#182029")
    draw = ImageDraw.Draw(chart)
    for i, k in enumerate(names):
        a = np.isfinite(ref.render(k, 192)[0])
        for j, (label, m) in enumerate([("21", old), ("22", new)]):
            b = np.isfinite(m.render(k, 192)[0])
            img = np.full((*a.shape, 3), [24, 32, 41], dtype=np.uint8)
            img[a & b] = [111, 134, 151]
            img[a & ~b] = [255, 89, 101]
            img[b & ~a] = [54, 234, 240]
            chart.paste(
                Image.fromarray(img).resize((240, 240), 0), (i * 240, j * 280 + 32)
            )
            draw.text(
                (i * 240 + 12, j * 280 + 7),
                f"v{label} {k}    -{(a & ~b).sum()}   +{(b & ~a).sum()}",
                font=ImageFont.load_default(size=16),
                fill="white",
            )
    chart.save(out / f"release/{tag}-masks.png")


for t in sys.argv[1:]:
    masks(t)
