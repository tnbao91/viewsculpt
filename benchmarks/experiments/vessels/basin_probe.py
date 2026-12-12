import numpy as np
from band_unseen import Mesh, dst, model, pics
from scipy import ndimage as nd

from viewsculpt.clay_math import pooled_light
from viewsculpt.images import prepare, unit


def light(m, views):
    data = []
    for v in views:
        if v.name == "top":
            continue
        z, N = m.render(v.name, len(v.mask))
        ok = nd.binary_erosion(v.mask & np.isfinite(z), iterations=2)
        data.append((N[ok], v.rgb.mean(2)[ok]))
    return pooled_light(data)


def probe(tag):
    obj = model(tag)
    m = Mesh.load(dst / f"{tag}.glb")
    views = prepare(pics(obj), 192, aligned=True)
    lit, dark = light(m, views)
    print(tag, lit, dark)
    top = next(v for v in views if v.name == "top")
    z, N = m.render("top", 192)
    truth = obj.render("top", 192)[0]
    mask = nd.binary_erosion(top.mask & np.isfinite(z), iterations=13)
    for f in np.arange(1.0, 2.21, 0.1):
        a = unit(N[mask] * [f, f, 1])
        err = abs(
            np.maximum(a @ lit[:3] + lit[3], a @ dark[:3] + dark[3])
            - top.rgb.mean(2)[mask]
        )
        print(
            round(f, 1),
            np.round(
                [
                    err.mean(),
                    np.minimum(err, 25).mean(),
                    np.mean(abs(truth[mask] - (z[mask] - 46) * f - 46)),
                ],
                3,
            ),
        )


if __name__ == "__main__":
    for tag in ["planter", "tripod"]:
        probe(tag)
