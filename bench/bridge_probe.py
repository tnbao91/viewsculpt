import numpy as np
from islands import field, inputs, nd, reference

from viewsculpt.volume import lifted

vs = list(inputs(reference("horse-up")).values())
hull = np.ones((192,) * 3, bool)
for view in vs:
    hull &= lifted(view.mask, view.R)
a = field(vs)
lab, num = nd.label(a > 0)
d, ids = nd.distance_transform_edt(lab != 1, return_indices=True)
i = np.unravel_index(np.argmin(np.where(lab == 2, d, np.inf)), lab.shape)
print("distance", d[i], i, ids[(slice(None),) + i])
for y in range(40, 85, 2):
    for m in [lab[:, :, :] > 0, hull]:
        v = m[52:87, y, 15:72]
        print(
            " ".join(
                str((s[0].start + 52, s[0].stop + 51, s[1].start + 15, s[1].stop + 14))
                for s in nd.find_objects(nd.label(v)[0])
            ),
            end=" / ",
        )
    print(y)
for j in range(3):
    m = hull.any(j) & ~(a > 0).any(j)
    print(
        j,
        m.sum(),
        [
            (sl, int(m[sl].sum()))
            for sl in nd.find_objects(nd.label(m)[0])
            if m[sl].sum() > 20
        ],
    )
