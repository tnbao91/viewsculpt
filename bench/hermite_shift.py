"""Measure a known two-pixel registration failure, without assuming a camera rig can resolve it."""

import numpy as np
from arch_fixture import pics
from freeform import Mesh, review, samples, verify
from hermite_cases import fixture, out
from PIL import Image

import viewsculpt
from audit import plot

assert "/hermite/final/isolate/" in viewsculpt.__file__
ref = fixture("pig")
inputs = pics(ref)
shifted = inputs["left"].copy()
shifted.paste((0, 0, 0, 0), (0, 0, 192, 192))
shifted.paste(inputs["left"], (2, 0))
a = np.asarray(shifted)[:, :, 3] > 127
b = np.asarray(inputs["right"])[:, ::-1, 3] > 127
scores = [(np.count_nonzero(np.roll(a, i, axis=1) ^ b), i) for i in range(-5, 6)]
print("pair", scores, flush=True)
corrected = Image.new("RGBA", (192, 192), shifted.getpixel((191, 0)))
corrected.paste(shifted, (min(scores)[1], 0))
assert np.array_equal(
    np.asarray(corrected)[:, :, 3], np.asarray(inputs["left"])[:, :, 3]
)
vs1 = viewsculpt.prepare(inputs, 192, aligned=True)
vs2 = viewsculpt.prepare({**inputs, "left": corrected}, 192, aligned=True)
assert all(
    np.array_equal(i.rgb, j.rgb) and np.array_equal(i.mask, j.mask)
    for i, j in zip(vs1, vs2, strict=True)
)
r = viewsculpt.reconstruct(
    {**inputs, "left": shifted}, aligned=True, size=192, fusion="clay"
)
obj = Mesh.load(r.save(out / "shift-pig.glb"))
base = Mesh.load(out / "hermite-pig.glb")
refs = dict(samples(ref))
for name, m in [("aligned", base), ("shifted", obj)]:
    print(name, verify(m, None), review(m, refs), flush=True)
plot(
    "hermite/release/shift.png",
    {"Reference": ref, "Aligned": base, "Left +2 px": obj},
    ["front", "left", 37, -45],
    True,
)
