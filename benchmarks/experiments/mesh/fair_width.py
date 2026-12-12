import sys

from fair_probe import View, inner, names, np, target

from viewsculpt.arches import runs

for tag in sys.argv[1:]:
    obj = target(tag)
    vs = [View(k, None, np.isfinite(obj.render(k, 192)[0])) for k in names]
    bot, top, r = inner.detect(vs)
    print(tag, top, bot, r)
    for v in vs[:2]:
        a = np.array(
            [
                np.diff(runs(row), axis=1).ravel() if len(runs(row)) == 2 else [-1, -1]
                for row in v.mask[top : bot - 3]
            ]
        )
        print(" ".join(str(i) for i in a[:, 0]))
