import numpy as np
from lamp import at
from part_fit import draw, project, shape
from scipy import ndimage as nd


def evidence(p, views, renders, light):
    size = len(views[0].mask)
    y, x = np.indices((size, size))
    result = []
    for v, ref in zip(views[1:], renders[1:]):
        origin, S = project(*shape(p[:7], p[7], size), v.R, size)
        t, d, bright = draw(x, y, origin, S, at(light, v.name))
        inside = (t > 0.03) & (d > ref - 1.5) & v.mask
        if inside.sum() < 10:
            continue
        observed = v.rgb.mean(2)
        error = abs(observed - bright)

        def high(img):
            return img - nd.gaussian_filter(img, 1.15)

        local = nd.binary_dilation(inside) & nd.binary_erosion(v.mask)
        a, b = high(np.where(inside, bright, observed))[local], high(observed)[local]
        result.append(
            (
                v.name,
                int(inside.sum()),
                np.median(error[inside]),
                np.std(observed[inside]),
                np.std(b),
                np.dot(a, b) / max(0.001, np.linalg.norm(a) * np.linalg.norm(b)),
            )
        )
    return result
