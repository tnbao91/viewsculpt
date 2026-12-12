"""Check whether overhead depth is necessary for the selected seed."""

from scipy.spatial.transform import Rotation
from track_cases import Mesh, inputs, shape

from viewsculpt import __file__
from viewsculpt.tracks import solve, tips

print(__file__)
for tag, sample, angles in [
    ("reverse", "trio", [-12, -21]),
    ("tilt", "trio", [15, 17]),
    ("unseen", "sprout", [-10, -24]),
]:
    m = shape(sample)
    vs = inputs(
        Mesh(
            m.vertices @ Rotation.from_euler("xy", angles, degrees=True).as_matrix().T,
            m.faces,
        )
    )
    print(tag, [tips(vs[k].mask)[:, 0].tolist() for k in ["front", "left"]])
    for flat in [False, True]:
        if flat:
            vs["top"].depth = vs["top"].depth * 0
        try:
            a, b, *_ = solve(vs.values())
            print(
                "flat depth",
                flat,
                "matched",
                len(a),
                "locations",
                a[:, 1].round(2),
                b[:, 1].round(2),
            )
        except ValueError as exc:
            print("flat depth", flat, exc)
