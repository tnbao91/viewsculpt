"""Score separating ridges against the independent source mesh, including rejected cases."""

import numpy as np
from edge49_review import save
from rib54_panel import meshes
from rib54_run import dst
from scipy import ndimage as nd

# View, aperture, axis normal to the divider, count. Only used in evaluation.
cases = {
    "bin": ("front", (51, 147, 62, 136), 0, 1),
    "locker": ("front", (52, 132, 48, 126), 0, 1),
    "dock": ("front", (52, 132, 48, 126), 1, 2),
    "split": ("front", (43, 143, 55, 133), 0, 1),
    "cross": ("front", (43, 143, 55, 133), 1, 1),
    "pair": ("front", (43, 143, 55, 133), 0, 2),
    "stub": ("front", (43, 143, 55, 133), 0, 1),
    "flank": ("left", (43, 143, 55, 133), 0, 1),
    "haze": ("front", (43, 143, 55, 133), 0, 1),
    "triple": ("front", (45, 153, 59, 135), 0, 3),
    "rear": ("back", (45, 153, 59, 135), 1, 1),
}
for t in ["softbar", "softlow", "bevel"]:
    cases[t] = ("front", (51, 147, 58, 136), 0, 1)
for t in ["bin", "locker", "dock"]:
    cases["blur-" + t] = cases[t]


def score(t):
    view, (a, b, c, d), axis, count = cases[t]

    def crop(m):
        z = m.render(view, 192)[0][c + 6 : d - 6, a + 6 : b - 6]
        assert np.isfinite(z).all()
        return z.T if axis else z

    ref, old, new = map(crop, meshes(t))
    floor = np.percentile(ref, 5)
    top = np.percentile(ref, 99)

    def strips(z):
        w = len(z) // 7
        return np.median(z[len(z) // 2 - w : len(z) // 2 + w], axis=0)

    def extract(z):
        row = strips(z)
        mid = (np.percentile(row, 10) + np.percentile(row, 98)) / 2
        return nd.binary_opening(row >= mid, structure=np.ones(3))

    ridges = extract(ref)
    assert nd.label(ridges)[1] == count, (t, count, nd.label(ridges)[1])
    low = ref < floor + 0.2
    high = ref > top - 0.25
    rows = []
    for name, z in [("before", old), ("after", new)]:
        predicted = extract(z)
        overlap = (predicted & ridges).sum() / (predicted | ridges).sum()
        hits = nd.label(predicted)[1]
        rows.append(
            dict(
                tag=t,
                stage=name,
                view=view,
                expected=count,
                detected=hits,
                ref_width=ridges.sum(),
                width=predicted.sum(),
                ridge_iou=overlap,
                ref_floor=floor,
                ref_top=top,
                mae_floor=abs(z[low] - ref[low]).mean(),
                mae_top=abs(z[high] - ref[high]).mean(),
                mae_interior=abs(z - ref).mean(),
                height_error=abs(
                    np.median(z[high]) - np.median(z[low]) - (top - floor)
                ),
            )
        )
    return rows


if __name__ == "__main__":
    rows = []
    for t in cases:
        pair = score(t)
        print(
            t,
            [
                (
                    r["detected"],
                    r["width"],
                    round(r["ridge_iou"], 2),
                    round(r["mae_interior"], 2),
                )
                for r in pair
            ],
            flush=True,
        )
        rows.extend(pair)
    save(dst / "structure.csv", rows)
    for k in ["ridge_iou", "mae_floor", "mae_top", "mae_interior", "height_error"]:
        x = np.array([r[k] for r in rows]).reshape(-1, 2)
        print(
            k, x.mean(0), "increased", np.array(list(cases))[x[:, 1] > x[:, 0] + 1e-5]
        )
