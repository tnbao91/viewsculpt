from scipy import ndimage as nd
from sweep79 import Mesh, np, old, prepare, rotate

for t in ["", "Side", "Reverse", "Yaw"]:
    p = old / ("SheenChair" + t + "-base")
    vs = prepare(
        {k: p / (k + ".png") for k in ["front", "left", "back", "right", "top"]},
        192,
        aligned=True,
    )
    m = Mesh.load(p / "standard.glb")
    a, b = rotate(m, vs, int(t == "Side"))
    top = b[4]
    grad = nd.gaussian_filter(top.rgb.max(2).astype(float), 0.85, order=(1, 0))
    lo = top.mask.argmax(0)
    x = np.where(b[0].mask[51])[0][20:-20]
    z = a.render("front", 192)[0] + 96
    print(
        t,
        np.quantile(lo[x], [0, 0.1, 0.5, 0.9, 1]),
        np.quantile(z[36:68, x].max(0) - lo[x], [0, 0.1, 0.5, 0.9, 1]),
    )
    for sign in [1, -1]:
        scores = np.array([np.median(grad[lo[x] + i, x] * sign) for i in range(15, 45)])
        print(
            (np.argsort(scores)[-5:] + 15),
            scores.max(),
            np.quantile(
                np.argmax([grad[lo[x] + i, x] * sign for i in range(15, 45)], axis=0)
                + 15,
                [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1],
            ),
        )
    for i in [39, 51, 63]:
        bs = 96 - a.render("back", 192)[0][:, ::-1]
        print(
            i,
            np.quantile(bs[i, x] - lo[x], [0.1, 0.5, 0.9]),
            np.quantile(z[i, x] - lo[x], [0.1, 0.5, 0.9]),
        )
