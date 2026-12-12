"""Independent checks of interior features, apparent shading and measured depth."""

import numpy as np
from scipy import ndimage as nd


def surface_checks(rgb, mask, z, normal, depth=None):
    """Image-space diagnostics. Shading is only a proxy under unknown lighting."""
    ok = mask & np.isfinite(z)
    report = dict(relative_depth_mae_px=None, shading_mae=None, feature_f1=None)
    if depth is not None:
        valid = ok & np.isfinite(depth)
        if valid.any():
            diff = z[valid] - depth[valid]
            report["relative_depth_mae_px"] = float(
                np.mean(abs(diff - np.median(diff)))
            )
    if normal is None:
        return report
    interior = nd.binary_erosion(ok, iterations=3)
    if interior.sum() < 40:
        return report
    gray = rgb @ np.array([0.2126, 0.7152, 0.0722]) / 255
    # Estimate one camera-relative directional light plus ambient illumination.
    ix = np.where(interior.ravel())[0]
    sample = ix[:: max(1, len(ix) // 30000)]
    A = np.column_stack([normal.reshape(-1, 3)[sample], np.ones(len(sample))])
    coeff = np.linalg.lstsq(A, gray.ravel()[sample], rcond=None)[0]
    estimate = np.clip(normal @ coeff[:3] + coeff[3], 0, 1)
    report["shading_mae"] = float(np.mean(abs(gray[interior] - estimate[interior])))

    def features(image):
        magnitude = nd.gaussian_gradient_magnitude(image, 0.85)
        return interior & (
            magnitude > max(0.012, np.percentile(magnitude[interior], 90))
        )

    observed, projected = features(gray), features(estimate)
    if observed.any() and projected.any():
        radius = max(1, round(len(z) / 128))

        def near(a, b):
            return np.mean(nd.binary_dilation(b, iterations=radius)[a])

        precision = near(projected, observed)
        recall = near(observed, projected)
        report["feature_f1"] = float(
            2 * precision * recall / max(1e-12, precision + recall)
        )
    return report
