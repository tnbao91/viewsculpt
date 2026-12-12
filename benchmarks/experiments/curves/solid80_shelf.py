"""Run with the intermediate wheel to quantify the rejected join."""

from importlib.metadata import version

import trimesh
from solid80 import views
from solid80_score import Mesh, csv, dst, np, paths

from viewsculpt.round_profile import proposals, refine

assert version("viewsculpt").endswith("audit.80.1")


def area(m, h):
    obj = trimesh.Trimesh(m.vertices * 96, m.faces, process=False)
    sec = obj.section([0, 1, 0], [0, h, 0])
    if sec is None:
        return 0
    return sum(abs(np.trapezoid(line[:, 0], line[:, 2])) for line in sec.discrete)


with (dst / "shelf.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["tag", "height", "reference", "rejected", "ship"])
    for t in ["Mist", "Elm", "Marquee"]:
        a, b, c = paths(t)
        vs = views(a.parent)
        cut = next(proposals(vs))[4]
        q, info = refine(Mesh.load(b), vs)
        assert info
        h = 96 - cut + 1.22
        row = [
            t,
            h,
            *[round(float(area(m, h)), 2) for m in [Mesh.load(a), q, Mesh.load(c)]],
        ]
        w.writerow(row)
        print(row, flush=True)
