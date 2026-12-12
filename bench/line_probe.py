import numpy as np
from part_trial import ROOT, views
from scipy import ndimage as nd

from viewsculpt import Mesh

src = Mesh.load(ROOT / "audit/parts/cli/reduced.glb")


def points(v):
    a = v.rgb.mean(2)
    high = a - nd.median_filter(a, 5)
    score = np.maximum(abs(high) - 8, 0)
    return (score > 5) & nd.binary_erosion(v.mask, iterations=2)


if __name__ == "__main__":
    for view in views:
        a = points(view)
        labs, n = nd.label(a, np.ones((3, 3)))
        print(view.name, a.sum(), n)
        for i, (sy, sx) in enumerate(nd.find_objects(labs), 1):
            yy, xx = np.where(labs == i)
            if len(yy) < 5:
                continue
            if view.name == "front" or (
                view.name in ["left", "right"] and 60 < sy.start < 82
            ):
                print(len(yy), sx.start, sx.stop - 1, sy.start, sy.stop - 1)


def candidates(src, views, threshold=11):
    size = len(views[0].mask)

    def data(v):
        a = v.rgb.mean(2)
        h = a - nd.median_filter(a, 5)
        z = src.render(v.name, size)[0]
        m = (
            nd.binary_erosion(v.mask, iterations=2)
            & np.isfinite(z)
            & (abs(h) >= threshold)
        )
        return m, z, h

    m, z, h = data(views[0])
    mid = (size - 1) / 2
    for v in views:
        if v.name not in ["left", "right"]:
            continue
        sign = 1 if v.name == "left" else -1
        a, b, c = data(v)
        rows = []
        for j in range(size):
            x = np.where(m[j])[0]
            for u in np.where(a[j])[0]:
                dz = sign * (u - mid) - z[j, x]
                dx = sign * (mid - x) - b[j, u]
                ok = (dx > -2) & (dx < 7) & (dz > -2) & (dz < 7)
                for i in x[ok]:
                    rows.append(
                        [
                            i,
                            j,
                            sign * (u - mid) + mid,
                            h[j, i],
                            c[j, u],
                            sign * (mid - i) - b[j, u],
                            sign * (u - mid) - z[j, i],
                        ]
                    )
        yield v.name, np.array(rows)
