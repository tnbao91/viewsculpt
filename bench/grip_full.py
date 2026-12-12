"""Confirm final-stage replay against an end-to-end run using cached predictions."""

import numpy as np
from grip_case import Mesh, model, out, pics, viewsculpt

assert "/grip/final/isolate/" in viewsculpt.__file__
for tag in ["case"]:
    result = viewsculpt.reconstruct(
        pics(model(tag)), size=192, aligned=True, fusion="clay", cache=out / tag
    )
    b = Mesh.load(out / f"release/{tag}.glb")
    print(tag, result.report["grip"], flush=True)
    np.testing.assert_array_equal(result.mesh.faces, b.faces)
    delta = np.linalg.norm(result.mesh.vertices - b.vertices, axis=1) * 96
    print("mean and maximum displacement", delta.mean(), delta.max())
    assert delta.max() < 0.001
