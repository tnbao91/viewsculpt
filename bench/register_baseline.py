"""Run shifted inputs with the existing aligned=True contract for comparison."""

import sys

import numpy as np
from freeform import Mesh, verify
from register_build import cases, root, shifted

import viewsculpt

assert "/register/final/isolate/" in viewsculpt.__file__
for tag in sys.argv[1:]:
    data = shifted(dict(np.load(root / f"{tag}.npz")), cases[tag])
    print(tag, flush=True)
    try:
        r = viewsculpt.reconstruct(
            data, aligned=True, size=192, fusion="clay", relative_color=tag == "spot"
        )
        obj = Mesh.load(r.save(root / f"raw-{tag}.glb"))
        print(tag, verify(obj, None), flush=True)
    except ValueError as exc:
        print(tag, exc, flush=True)
