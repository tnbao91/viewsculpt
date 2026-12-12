import numpy as np
from tube_cases import pics, ref

from viewsculpt import prepare
from viewsculpt.clay import gaps, measure
from viewsculpt.sweep import polish, seeds, tube

vs = prepare(pics(ref("curl")), 192, aligned=True)
p, r = seeds(vs)
m, _ = tube(vs, 2, p, r)
for i in range(4):
    if i:
        m = polish(m, vs)
    print(i, measure(m, vs), flush=True)
    for v in vs:
        a = np.isfinite(m.render(v.name, 192)[0])
        print(
            v.name,
            round((a & v.mask).sum() / (a | v.mask).sum(), 5),
            [(int(g.sum()), round(a[g].mean(), 5)) for g in gaps(v.mask)],
            flush=True,
        )
