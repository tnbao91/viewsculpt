"""Conservative clay-only diagnostic. A low score does not prove uniform albedo."""

import numpy as np
from micro_surface import light, project
from scipy import ndimage as nd

from viewsculpt.mesh import normals


def inspect(mesh, views):
    n = normals(mesh.vertices, mesh.faces)
    checks = {}
    for view in views:
        p, _, inside, _ = project(
            mesh.vertices * (len(view.mask) / 2), mesh.faces, n, view
        )
        if inside.sum() < 50:
            checks[view.name] = dict(reason="too little overlap")
            continue
        gray = view.rgb.mean(2)
        c, floor = light(p, gray, inside)
        predicted = np.maximum(p @ c[:3] + c[3], floor)
        response = gray / np.maximum(1, predicted)
        gradient = sum(np.linalg.norm(np.gradient(p, axis=i), axis=2) for i in (0, 1))
        smooth = inside & (nd.maximum_filter(gradient, 3) < 0.048 * 192 / len(p))
        median = np.median(response[inside])
        deviation = np.median(abs(response[inside] - median))
        outlier = (np.abs(response - median) > max(0.18, 6 * deviation)) & smooth
        lum = np.maximum(gray, 20)
        chroma = view.rgb / lum[..., None]
        color = np.linalg.norm(chroma - np.median(chroma[inside], axis=0), axis=2)
        asym = float(outlier.sum() / inside.sum())
        colored = float((color[inside] > 0.13).mean())
        reason = None
        if colored > 0.03:
            reason = "nonuniform color"
        elif asym > 0.006:
            reason = "contrast on low-curvature surface"
        elif np.std(gray[inside]) < 2:
            reason = "insufficient shading"
        checks[view.name] = dict(outliers=asym, color=colored, reason=reason)
    return checks
