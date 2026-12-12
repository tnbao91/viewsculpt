import numpy as np
from scipy import ndimage as nd
from sweep79_check import c, frames, prepare, root

from viewsculpt.sections import spans

for t in ["Tilted", "Screen", "Slant-base", "Tilt-base", "SheenChairYaw-base"]:
    p = root / t
    vs = prepare({k: p / (k + ".png") for k in c.names}, 192, aligned=True)
    name, b, start, cut, width = next(frames(vs))
    top = b[4]
    g = nd.gaussian_filter(top.rgb.max(2).astype(float), 0.85, order=(1, 0))
    u, v = [spans(q.mask[cut + 2]).mean(1) for q in b[:2]]
    print(t, u, v)
    x = np.arange(round(u[0]), round(u[1]))
    for sign in [-1, 1]:
        slope = sign * np.ptp(v) / np.ptp(u)
        z = np.rint((x - u.mean()) * slope + v.mean()).astype(int)
        steps = np.arange(5, int(width * 0.27))
        vals = g[z + steps[:, None], x]
        strength = np.median(vals, axis=1)
        i = abs(strength).argmax()
        print(
            round(slope, 2),
            steps[i],
            strength[i],
            np.mean(abs(vals[i]) > 15),
            z.min(),
            z.max(),
        )
