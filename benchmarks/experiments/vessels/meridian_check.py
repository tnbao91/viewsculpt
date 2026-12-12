import sys

import numpy as np
from meridian_cases import Mesh, out, pics, root, shape

from viewsculpt import meridian
from viewsculpt.images import prepare
from viewsculpt.metrics import score
from viewsculpt.surface import conflicts


def case(tag):
    m = Mesh.load(
        root.parent / "shell/release/flatbase.glb"
        if tag == "flatbase"
        else out / f"{tag}-before.glb"
    )
    o = shape(tag)
    vs = prepare(pics(o), 192, aligned=True)
    return o, m, vs


def run(tag):
    o, m, vs = case(tag)
    try:
        b, report = meridian.recover(m, vs)
    except ValueError as e:
        print(tag, e)
        return
    print(tag, report)
    a = o.render("top", 192)
    for item in (m, b):
        r = score(a, item.render("top", 192))
        print(
            tag, *[round(r[k], 3) for k in ["depth_mae", "normal_deg", "detail_corr"]]
        )

    def cross(v):
        p, q, r = v[m.faces.T]
        return np.cross(q - p, r - p)

    N = cross(m.vertices)
    ratio = (N * cross(b.vertices)).sum(1) / (N * N).sum(1)
    print(
        "ratio",
        ratio.min(),
        (ratio < 0.25).sum(),
        conflicts(b.vertices.astype("f").astype(float), b.faces)[1],
    )


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)
