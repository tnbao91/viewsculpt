"""Compare rendered geometry against a calibrated reference, without using color."""

import numpy as np
from scipy import ndimage as nd


def silhouette(reference, visible):
    a, b = reference, visible

    def edge(mask):
        return mask ^ nd.binary_erosion(mask)

    distance = float(len(a))
    if a.any() and b.any():
        e, f = edge(a), edge(b)
        distance = float(
            np.percentile(
                np.r_[
                    nd.distance_transform_edt(~e)[f], nd.distance_transform_edt(~f)[e]
                ],
                95,
            )
        )
    return dict(
        iou=float(np.sum(a & b) / np.sum(a | b)) if (a | b).any() else None,
        missing_px=int(np.sum(a & ~b)),
        extra_px=int(np.sum(b & ~a)),
        edge_p95_px=distance,
    )


def score(reference, candidate):
    truth, N = reference
    z, P = candidate
    a, b = np.isfinite(truth), np.isfinite(z)

    if not (a & b).any():
        raise ValueError("No visible overlap")
    shape = silhouette(a, b)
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
        iou=shape["iou"],
        edge_p95=shape["edge_p95_px"],
        samples=int(ok.sum()),
        depth_mae=float(np.mean(abs(diff))),
        relative_depth_mae=float(np.mean(abs(diff - np.median(diff)))),
        normal_deg=float(
            np.degrees(np.arccos(np.clip((N[ok] * P[ok]).sum(1), -1, 1))).mean()
        ),
        detail_corr=corr(hf, test),
        detail_mae=float(np.mean(abs(hf - test))),
    )
