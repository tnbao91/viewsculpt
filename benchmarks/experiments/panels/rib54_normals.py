"""Measure bias from the normal convention without changing vertex locations."""

import numpy as np
from caps52_normals import weighted
from edge49_review import save
from rib54_panel import meshes
from rib54_run import dst, images

from viewsculpt import prepare
from viewsculpt.clay import measure
from viewsculpt.mesh import render, rotation


class Angular:
    def __init__(self, m):
        self.m = m
        self.n = weighted(m)

    def render(self, k, size):
        return render(
            self.m.vertices * (size / 2), self.m.faces, rotation(k), size, self.n
        )


def compare(t):
    vs = prepare(images(t), 192, aligned=True)
    out = []
    for stage, m in zip(["source", "before", "after"], meshes(t), strict=True):
        n = Angular(m)
        out.append(
            dict(tag=t, stage=stage, area=measure(m, vs), angular=measure(n, vs))
        )
    print(
        t,
        np.round([[r["area"], r["angular"]] for r in out]).astype(int).tolist(),
        flush=True,
    )
    return out


if __name__ == "__main__":
    rows = []
    for t in [
        "bin",
        "blur-bin",
        "dock",
        "locker",
        "flank",
        "split",
        "cross",
        "blur-locker",
        "haze",
        "blur-dock",
    ]:
        rows.extend(compare(t))
    save(dst / "lighting.csv", rows)
