import numpy as np
from arms72_planes import supported
from planes73_cases import c, root, tags
from planes73_screen import archive

from viewsculpt import prepare


def proposals(views):
    choices = {}
    for ax in range(3):
        for sign in [-1, 1]:
            opts = []
            for pos, support in supported(views, ax, sign):
                score = np.prod(
                    [sum(b - a for a, b in set(spans)) for spans in support.values()]
                )
                opts.append((score, pos, support))
            if not opts:
                return
            choices[ax, sign] = max(opts, key=lambda x: x[0])
    bounds = np.array([[choices[i, s][1] for s in [-1, 1]] for i in range(3)])
    lengths = np.diff(bounds).ravel()
    if lengths.min() < 14:
        return
    cover = []
    for _, _, spans in choices.values():
        cover.append(
            [
                sum(
                    max(0, min(b, bounds[k, 1]) - max(a, bounds[k, 0]))
                    for a, b in set(parts)
                )
                / lengths[k]
                for k, parts in spans.items()
            ]
        )
    return bounds, np.array(cover)


if __name__ == "__main__":
    for t, d, vs in list(archive()) + [
        (
            t,
            root / t,
            prepare({n: root / t / (n + ".png") for n in c.names}, 192, aligned=True),
        )
        for t in tags
    ]:
        q = proposals(vs)
        if q:
            b, co = q
            print(
                t, b.ravel().astype(int), np.round(co.min(1), 2), np.round(co.mean(), 2)
            )
