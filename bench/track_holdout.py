"""Test unchanged wheels after a fixed two-axis rotation of the three-stem source."""

import sys

from filter_trial import review
from scipy.spatial.transform import Rotation
from track_cases import Mesh, dest, inputs, shape, verify
from transfer_review import samples

import viewsculpt
from audit import plot

test = sys.argv[2] if len(sys.argv) > 2 else "tilt"
ref = shape("sprout" if test == "unseen" else "trio")
angles = {"tilt": [15, 17], "reverse": [-12, -21], "unseen": [-10, -24]}[test]
rotation = Rotation.from_euler("xy", angles, degrees=True).as_matrix()
ref = Mesh(ref.vertices @ rotation.T, ref.faces)
print("bounds", ref.vertices.min(0), ref.vertices.max(0), flush=True)
assert abs(ref.vertices).max() < 0.99
if sys.argv[1] == "compare":
    models = {"Reference": ref}
    refs = dict(samples(ref))
    for ver, label in [
        ("sweep", "audit.5"),
        ("tracks", "audit.6"),
        ("tilt", "audit.7"),
        ("rescue", "audit.9"),
    ]:
        p = dest / (ver + f"-{test}.glb")
        if not p.exists():
            continue
        m = Mesh.load(p)
        models[label] = m
        print(label, verify(m, None), review(m, refs))
    plot(f"tracks/release/{test}.png", models, ["front", 37, 125, -45], True)
else:
    version = sys.argv[1]
    assert f"/{version}/isolate/" in viewsculpt.__file__
    vs = inputs(ref)
    r = viewsculpt.reconstruct(list(vs.values()), aligned=True, size=192, fusion="clay")
    print(r.save(dest / f"{version}-{test}.glb"), r.report["comparison"], flush=True)
