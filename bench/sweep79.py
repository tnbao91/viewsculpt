from pathlib import Path

import numpy as np
from link78_score import Mesh, reference, samples, score

from viewsculpt import crossbar as cb
from viewsculpt import prepare
from viewsculpt.contour import errors
from viewsculpt.images import View
from viewsculpt.mesh import rotation
from viewsculpt.multiview import topology

root = Path("audit/sweep79")
old = root.parent / "link78"


def rotate(m, views, k):
    names = ["front", "left", "back", "right"]
    d = {v.name: v for v in views}
    top = d["top"]
    a = Mesh(m.vertices @ rotation(-90 * k).T, m.faces)
    b = [
        View(n, d[names[(j + k) % 4]].rgb, d[names[(j + k) % 4]].mask)
        for j, n in enumerate(names)
    ]
    return a, b + [View("top", np.rot90(top.rgb, k), np.rot90(top.mask, k))]


def test(t):
    tag = "SheenChair" + t + "-base"
    p = old / tag
    vs = prepare(
        {k: p / (k + ".png") for k in ["front", "left", "back", "right", "top"]},
        192,
        aligned=True,
    )
    m = Mesh.load(p / "standard.glb")
    k = 1 if t == "Side" else 0
    a, b = rotate(m, vs, k)
    print(t, topology(a.vertices, a.faces), [int(x.sum()) for x in errors(a, b)])
    try:
        q, info = cb.correct(a, b)
    except ValueError as e:
        print(e)
        return
    q = Mesh(q.vertices @ rotation(90 * k).T, q.faces)
    s = [
        score(x, y)
        for (_, x), (_, y) in zip(samples(Mesh.load(reference(tag))), samples(q))
    ][5:]
    print(
        info,
        [float(np.mean([a[k] for a in s])) for k in ["depth_mae", "iou", "normal_deg"]],
    )
    q.save(root / (tag + ".glb"))


if __name__ == "__main__":
    for t in ["", "Side", "Reverse", "Yaw"]:
        test(t)
