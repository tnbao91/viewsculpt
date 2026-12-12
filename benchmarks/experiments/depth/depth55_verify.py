"""Confirm standalone fits reproduce every accepted output in the comparison."""

import numpy as np
from depth55_cast import folder, images, tags

from viewsculpt import Mesh
from viewsculpt.shadow_depth import reconstruct_panel

for t in tags:
    m, r = reconstruct_panel(images(t))
    obj = Mesh.load(folder / t / "shell/selected.glb")
    np.testing.assert_array_equal(m.vertices, obj.vertices)
    np.testing.assert_array_equal(m.faces, obj.faces)
    print(t, r, flush=True)
