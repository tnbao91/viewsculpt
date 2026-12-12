"""Probe the independent leg path directly on separated and joined bases."""

import numpy as np
from arch_fixture import model
from body_build import verify
from fair_build import Mesh, View, inner, names, root
from hidden_score import distances, probes

assert "/sections/final/isolate/" in inner.__file__
for tag in ("joined", "ottoman"):
    obj = model(tag)
    vs = [View(k, None, np.isfinite(obj.render(k, 192)[0])) for k in names]
    m = Mesh.load(root.parent / f"arches/pigment-final-{tag}.glb")
    try:
        b, info = inner.without_belly(m, vs)
    except ValueError as error:
        print(tag, error)
        assert tag == "joined"
        continue
    assert tag == "ottoman"
    print(tag, info, verify(b, None))
    for seed in (1729, 8047):
        p, s = probes(obj, seed)
        print(seed, (~s).sum(), *(distances(x, p[~s]).mean() for x in (m, b)))
