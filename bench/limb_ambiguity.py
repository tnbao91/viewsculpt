from limb_transfer import np, truth, verify
from lod_repair import issues
from sweep_probe import names, photo

from audit import plot
from viewsculpt.metrics import score

for old, new in [
    ("horse", "clean"),
    ("horse-up", "clean-up"),
    ("stool", "stool"),
    ("rack", "rack"),
]:
    a = truth(old)
    b = truth(new, reverse=True)
    print(old, new, issues(a)[1], verify(b, None))
    for k in [*names, 37]:
        u = a.render(k, 192)
        v = b.render(k, 192)
        p, q = [np.asarray(photo(*pair)).astype(int) for pair in (u, v)]
        valid = (p[:, :, 3] > 0) & (q[:, :, 3] > 0)
        print(
            k,
            "pixels",
            np.sum((p != q).any(2)),
            "alpha",
            np.sum(p[:, :, 3] != q[:, :, 3]),
            "visible MAE",
            np.abs(p[valid, :3] - q[valid, :3]).mean(),
            "IoU",
            score(u, v)["iou"],
        )
    if new == old:
        plot(
            "limbs/release/" + old + "-ambiguity.png",
            {"A": a, "B": b},
            ["front", "left", "top", 37],
            False,
        )
