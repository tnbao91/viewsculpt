from scipy import ndimage as nd
from sweep79 import (
    Mesh,
    errors,
    np,
    old,
    prepare,
    reference,
    root,
    rotate,
    rotation,
    samples,
    score,
)

from viewsculpt.contour import project
from viewsculpt.surface import guard


def warp(a, b, start, cut, rim):
    n = len(b[0].mask)
    front = a.render("front", n)[0] + n / 2
    back = n / 2 - a.render("back", n)[0][:, ::-1]
    y, x = np.indices(front.shape)
    inside = (y >= start) & (y < cut) & np.isfinite(front)
    low = b[4].mask.argmax(0)
    dist = nd.distance_transform_edt(inside)
    core = dist > 3
    peak = np.max(np.where(core, front, 0), axis=0)
    cols = core.any(0)
    gap = np.where(cols, rim + low - peak, 0)
    alpha = np.clip(gap, 0, 0.44 * rim)
    print("gap", np.quantile(gap[cols], [0.1, 0.5, 0.9]))
    high = np.where(b[1].mask, x + 1, 0).max(1)
    offset = np.minimum(
        nd.gaussian_filter1d(alpha, 3)[None, :], high[:, None] - 0.5 - front
    )
    dz = nd.gaussian_filter(
        np.where(inside, np.maximum(0, offset) * np.clip(dist / (rim * 0.27), 0, 1), 0),
        1.8,
    )
    v = a.vertices * n / 2
    X, Y, Z = (v * [1, -1, 1] + (n - 1) / 2).T

    def at(z):
        return nd.map_coordinates(z, [Y, X], order=1)

    def fill(z):
        return z[
            tuple(
                nd.distance_transform_edt(
                    ~inside, return_indices=True, return_distances=False
                )
            )
        ]

    u = at(nd.gaussian_filter(fill(front), 2))
    lower = at(nd.gaussian_filter(fill(back), 2))
    v[:, 2] += at(dz) * np.clip((Z + 0.5 - lower) / np.maximum(2, u - lower), 0, 1)
    vv, stats = guard(a.vertices, v * 2 / n, a.faces)
    print("guard", stats["changed"])
    return Mesh(vv, a.faces)


def test(t):
    tag = "SheenChair" + t + "-base"
    p = old / tag
    vs = prepare(
        {k: p / (k + ".png") for k in ["front", "left", "back", "right", "top"]},
        192,
        aligned=True,
    )
    m = Mesh.load(p / "standard.glb")
    k = int(t == "Side")
    a, b = rotate(m, vs, k)
    print(t, [int(x.sum()) for x in errors(a, b)])
    q = warp(a, b, 29, 76, 28)
    gt = list(samples(Mesh.load(reference(tag))))[5:]
    for i in range(2):
        print([int(x.sum()) for x in errors(q, b)])
        z = Mesh(q.vertices @ rotation(90 * k).T, q.faces)
        s = [score(x, y) for (_, x), (_, y) in zip(gt, list(samples(z))[5:])]
        print(
            [
                float(np.mean([a[k] for a in s]))
                for k in ["depth_mae", "iou", "normal_deg"]
            ]
        )
        if i == 0:
            q = project(q, b, steps=4, passes=3)
    z.save(root / (tag + "-warp.glb"))


if __name__ == "__main__":
    for t in ["Reverse", "Yaw", "Side", ""]:
        test(t)
