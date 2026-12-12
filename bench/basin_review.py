import numpy as np
from basin_probe import Mesh, dst, model, pics, prepare
from transfer_review import names, samples

from viewsculpt.basin import recover
from viewsculpt.metrics import score
from viewsculpt.surface import conflicts


def review(tag):
    o = model(tag)
    m = Mesh.load(dst / f"{tag}.glb")
    vs = prepare(pics(o), 192, aligned=True)
    b, info = recover(m, vs)
    print(tag, info)

    def cross(m):
        a, b, c = m.vertices[m.faces.T]
        return np.cross(b - a, c - a)

    N = cross(m)
    ratio = (N * cross(b)).sum(1) / (N * N).sum(1)
    print(
        "face",
        ratio.min(),
        (ratio < 0.25).sum(),
        conflicts(b.vertices.astype("f").astype(float), b.faces)[1],
    )
    truth = dict(samples(o))
    for model_ in [m, b]:
        r = {k: score(truth[k], val) for k, val in samples(model_)}
        print(
            "top",
            r["top"],
            "novel",
            np.mean(
                [
                    [row[key] for key in ["iou", "depth_mae", "normal_deg"]]
                    for k, row in r.items()
                    if k not in names
                ],
                0,
            ),
        )
    for k in names:
        a = m.render(k, 192)[0]
        c = b.render(k, 192)[0]
        mask = np.isfinite(a) & np.isfinite(c)
        print(k, (np.isfinite(a) ^ np.isfinite(c)).sum(), abs(a[mask] - c[mask]).max())


if __name__ == "__main__":
    for t in ["planter", "tripod"]:
        review(t)
