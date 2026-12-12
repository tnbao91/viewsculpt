"""Check persisted sRGB inputs with both explicit and inferred response."""

import numpy as np
from gamma56_eval import inputs
from gamma56_summary import folder
from PIL import Image

from viewsculpt import Mesh
from viewsculpt.shadow_depth import reconstruct_panel

for i in (55, 32, 2):
    path = folder / str(i)
    d = path / "srgb-input"
    d.mkdir(exist_ok=True)
    for k, img in inputs(path, "srgb").items():
        Image.fromarray(img).save(d / f"{k}.png")
    for key in ("auto", "srgb"):
        m, p = reconstruct_panel({f.stem: f for f in d.glob("*.png")}, transfer=key)
        old = Mesh.load(path / "auto.glb")
        np.testing.assert_array_equal(m.vertices, old.vertices)
        np.testing.assert_array_equal(m.faces, old.faces)
        print(i, key, p, flush=True)
