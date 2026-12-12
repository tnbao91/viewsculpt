"""Use matched peaks to separate thin signals from neighboring rounded surfaces."""

import numpy as np
from curve_detect import seeds
from scipy.spatial import cKDTree


def more(mesh, views, parts, covered):
    y, x = np.indices(views[0].mask.shape)
    exclude = np.zeros(x.shape, bool)
    for p in parts:
        exclude |= ((x - p[0]) / p[2]) ** 2 + ((y - p[1]) / p[3]) ** 2 < 1.16**2
    seen = [np.array(row["points"])[:, :2] for row in covered]
    for threshold, gap in [(19, 2.45), (22, 3), (14, 2.6), (10, 2.45)]:
        for offset in [0, -0.5, 0.5, -1, 1]:
            for c, p in seeds(
                mesh, views, threshold, gap, offset=offset, exclude=exclude
            ):
                if any(
                    np.median(cKDTree(old).query(p[:, :2])[0]) < 2.65 for old in seen
                ):
                    continue
                seen.append(p[:, :2])
                yield c, p
