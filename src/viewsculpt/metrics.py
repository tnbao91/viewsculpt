"""Compare rendered geometry against a calibrated reference, without using color."""

import numpy as np
from scipy import ndimage as nd


def score(reference, candidate):
    truth, N = reference
    z, P = candidate
    a, b = np.isfinite(truth), np.isfinite(z)

    def edge(m):
        return m ^ nd.binary_erosion(m)

    if not (a & b).any():
        raise ValueError("No visible overlap")
    d = np.r_[
        nd.distance_transform_edt(~edge(a))[edge(b)],
        nd.distance_transform_edt(~edge(b))[edge(a)],
    ]
    ok = nd.binary_erosion(a & b, iterations=2)
    if not ok.any():
        ok = a & b
    diff = z[ok] - truth[ok]

    def high(x, mask):
        y = np.where(mask, x, 0.0)
        return y - nd.gaussian_filter(y, 2) / np.maximum(
            nd.gaussian_filter(mask.astype(float), 2), 1e-6
        )

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if min(x.std(), y.std()) > 1e-7 else None

    fine = nd.binary_erosion(ok, iterations=2)
    if not fine.any():
        fine = ok
    hf = high(truth, a)[fine]
    test = high(z, b)[fine]
    return dict(
        iou=float((a & b).sum() / (a | b).sum()),
        edge_p95=float(np.percentile(d, 95)),
        samples=int(ok.sum()),
        depth_mae=float(np.mean(abs(diff))),
        relative_depth_mae=float(np.mean(abs(diff - np.median(diff)))),
        normal_deg=float(
            np.degrees(np.arccos(np.clip((N[ok] * P[ok]).sum(1), -1, 1))).mean()
        ),
        detail_corr=corr(hf, test),
        detail_mae=float(np.mean(abs(hf - test))),
    )
