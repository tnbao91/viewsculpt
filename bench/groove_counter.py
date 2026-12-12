"""Check for a real relief erased by the color experiment."""

from dataclasses import replace

import numpy as np
from groove_cases import fixture, out, painted
from groove_detect import Mesh, current
from groove_paint import neutralize
from sweep_probe import names, photo

from viewsculpt import prepare

blank = fixture("blank")
base = prepare({k: photo(*blank.render(k, 192)) for k in names}, 192, aligned=True)
for tag in ["paint", "panel"]:
    camera = "front" if tag == "paint" else "back"
    region = (
        (slice(110, 126), slice(70, 130))
        if tag == "paint"
        else (slice(65, 117), slice(114, 130))
    )
    if tag == "paint":
        vs = painted(blank)
    else:
        _, vs, _, _ = current(tag)
        f = next(v for v in vs if v.name == camera)
        rgb = f.rgb.copy()
        rgb[55:130, 113:131] = rgb[55:130, 113:131] * [1, 0.5, 0.25]
        vs = [replace(v, rgb=rgb) if v.name == camera else v for v in vs]
    v = next(v for v in vs if v.name == camera)
    other = next(v for v in base if v.name == camera)
    preserved = neutralize(v, True)
    print(
        tag,
        "preserved",
        np.ptp(preserved.rgb[region].mean(2)),
        "different from blank",
        np.any(other.rgb != preserved.rgb, 2).sum(),
    )
    processed = neutralize(v)
    print(
        tag,
        "changed",
        np.any(v.rgb != processed.rgb, 2).sum(),
        "different from blank",
        np.any(other.rgb != processed.rgb, 2).sum(),
        "before range",
        np.ptp(v.rgb[region].mean(2)),
        "after",
        np.ptp(processed.rgb[region].mean(2)),
    )
a, b = [Mesh.load(out / f"{t}.glb") for t in ["neutral", "relief19-blank"]]
print(
    "identical geometry",
    np.array_equal(a.vertices, b.vertices),
    np.array_equal(a.faces, b.faces),
)
