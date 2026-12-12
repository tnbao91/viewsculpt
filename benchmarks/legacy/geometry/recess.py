"""Estimate a tilted inset's depth from its exposed lower wall in clay views."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize

from ..fusion.clay import measure
from ..fusion.clay_math import fragments, grad
from ..fusion.sweep import illumination
from ..mesh import Mesh
from ..mesh.surface import conflicts, guard
from ..refinement.detail import diffuse, diffusion
from .contour import errors, lock
from .grip import preserve


def integrate(angle, profile, ambient):
    """Invert the two bright lobes of a rounded step under directional light.

    Image y runs down. The normal turns toward the light, past it on the
    exposed wall and back through it on the outer fillet. Integrate the
    camera-space slope projected onto the panel normal.
    """
    if not 0.15 < angle < 0.57 or len(profile) < 12:
        return None
    first = int(np.argmax(profile[:11]))
    peak = profile[first]
    if first < 3 or peak - profile[0] < 20 or profile[0] - ambient < 25 or peak >= 251:
        return None
    ends = np.flatnonzero(profile[first:] < profile[0] + 3)
    if not len(ends) or ends[0] < 3:
        return None
    h = profile[: first + ends[0] + 1]
    last = first + 2 + int(np.argmax(h[first + 2 :]))
    if (
        h[last] - h[first:last].min() < 3
        or h[last] < peak - 18
        or abs(h[-1] - h[0]) > 6
    ):
        return None
    phi = np.arccos(np.clip((h - ambient) / (peak - ambient), -1, 1))
    beta = phi[0] - angle
    if not 0.30 < beta < 0.95:
        return None
    theta = beta - phi
    theta[first + 1 : last] = beta + phi[first + 1 : last]
    theta[[first, last]] = beta
    theta = np.clip(theta, -angle, np.pi / 2 - angle)
    distance = (np.tan(theta) * np.cos(angle) + np.sin(angle)).sum()
    return float(distance), last


def proposals(v, side):
    gray = v.rgb.mean(2)
    flat = nd.binary_erosion(v.mask) & (
        nd.maximum_filter(gray, 3) - nd.minimum_filter(gray, 3) < 1
    )
    labels, _ = nd.label(flat)
    for i in np.flatnonzero(np.bincount(labels.ravel()) >= 500):
        if not i:
            continue
        y, x = np.where(labels == i)
        x0, r, t, h = map(int, (x.min(), x.max(), y.min(), y.max()))
        if (
            min(r - x0, h - t) < 20
            or len(x) < 0.88 * (r - x0 + 1) * (h - t + 1)
            or min(x0, t, 191 - r, 191 - h) < 12
        ):
            continue
        rows = np.arange(t, h + 1)
        valid = side.mask[rows].any(1)
        if not valid.all():
            continue
        # Last occupied sample in a left-side view, plus half a pixel.
        z = 96 - side.mask[rows, ::-1].argmax(1)
        for _ in range(4):
            slope, b = np.polyfit(-rows[valid], z[valid], 1)
            valid = abs(z - (b - rows * slope)) < 0.8
            if valid.mean() < 0.7:
                break
        if valid.mean() < 0.7:
            continue
        angle = np.arctan(slope)
        col = abs(np.arange(192) - (x0 + r) / 2) < (r - x0) * 0.27
        profile = np.median(gray[h : h + 24, col], axis=1)
        base = np.percentile(gray[v.mask], 1)
        fit = integrate(angle, profile, base)
        if fit is None:
            continue
        depth, last = fit
        if not 5 < depth < 23:
            continue
        left = np.median(gray[t:h, x0 - 11 : x0 + 1], axis=0)[::-1]
        right = np.median(gray[t:h, r : r + 12], axis=0)
        top = np.median(gray[t - 11 : t + 1, x0:r], axis=1)[::-1]
        i = int(left.argmin())
        j = int(top.argmin())
        if not (
            3 <= i <= 9
            and 2 <= j <= 9
            and left[i] < profile[0] - 24
            and top[j] < profile[0] - 10
            and right[: i + 1].max() > profile[0] + 8
        ):
            continue
        if not v.mask[t - j : h + last + 1, x0 - i : r + i + 1].all():
            continue
        yield dict(
            view=v.name,
            rect=[x0, r, t, h],
            slope=float(slope),
            intercept=float(b),
            depth=depth,
            side=i,
            top=j,
            bottom=last,
        )


def carve(m, v, p):
    x0, r, t, h = p["rect"]
    b, s = p["intercept"], p["slope"]
    c = 1 / np.hypot(1, s)
    z = m.render(v.name, 192)[0]
    dif = b - s * np.arange(t, h)[:, None] - z[t:h, x0:r]
    prev = np.median(dif)
    delta = p["depth"] / c - prev
    if not (np.isfinite(dif).all() and dif.std() < 1.6 and prev > 1 and 2 < delta < 19):
        raise ValueError("No consistent shallow floor")
    p["prior_depth"] = float(prev * c)
    try:
        import manifold3d as md
    except ImportError as exc:
        raise ValueError("Inset cutting requires manifold3d") from exc
    from skimage.measure import marching_cubes

    # Rotate the rounded cutter around the centre of the opening. The floor
    # sits depth units behind the tilted outer plane along its normal.
    top = t - p["top"] + 0.5
    bottom = h + p["bottom"]
    row = (top + bottom) / 2
    radius = max(2, p["side"] - 2)
    depth = p["depth"]
    half = [(r - x0) / 2 + p["side"] + 0.5, (bottom - top) / (2 * c), 10 + depth / 2]
    axes = [
        np.maximum(
            abs(np.arange(-np.ceil(d) - 3, np.ceil(d) + 4)) - d + radius, 0
        ).astype("f")
        for d in half
    ]
    x, y, z = axes
    sdf = (
        np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2)
        - radius
    )
    verts, faces, *_ = marching_cubes(
        nd.gaussian_filter(sdf, 0.6), 0, allow_degenerate=False
    )
    verts = verts - (np.array(sdf.shape) - 1) / 2
    a, d, e = verts[faces.T]
    if (a * np.cross(d, e)).sum() < 0:
        faces = faces[:, ::-1].copy()
    R = np.array([[1, 0, 0], [0, c, -s * c], [0, s * c, c]])
    verts[:, 2] += 10 - depth / 2
    verts = verts @ R.T + [(x0 + r) / 2 - 95.5, 95.5 - row, b - s * row]

    def solid(x, f):
        return md.Manifold(
            md.Mesh(np.asarray(x, dtype="f"), np.asarray(f, dtype=np.uint32))
        )

    source = solid(m.vertices, m.faces)
    cut = (source - solid(verts @ v.R / 96, faces)).simplify(1e-6)
    if (
        cut.status() != md.Error.NoError
        or cut.is_empty()
        or cut.genus() != source.genus()
        or len(cut.decompose()) != 1
    ):
        raise ValueError("Unsafe inset topology")
    mesh = cut.to_mesh()
    obj = Mesh(
        np.array(mesh.vert_properties[:, :3], float), np.array(mesh.tri_verts, np.int64)
    )
    if conflicts(obj.vertices, obj.faces)[0].size:
        raise ValueError("Unstable cut surface")
    return obj


def polish(m, obj, vs, p, steps=26):
    data, _, lights = illumination(m, vs)
    v = obj.vertices * 96
    f = obj.faces
    x0, r, t, h = p["rect"]
    x, y, z = (v @ vs[0].R.T).T
    x, y = x + 95.5, 95.5 - y
    edge = np.minimum.reduce(
        [x - x0 + p["side"], r - x + p["side"], y - t + p["top"], h - y + p["bottom"]]
    )
    mask = (abs(edge) < 2) & (abs(z - p["intercept"] + p["slope"] * y) < 3)
    K = diffusion(v, f)
    fixed = np.zeros(len(v), bool)
    for side in vs[1:]:
        ids = fragments(v @ side.R.T, f, 192)[0]
        fixed[f[ids[ids >= 0]]] = True
    for _ in range(2):
        mask = (K @ mask.astype(float)) > 0
    mask = mask & ~fixed

    if not mask.any():
        raise ValueError("Missing visible rim")

    def objective(y):
        offset = np.zeros_like(v)
        offset[mask] = y.reshape(-1, 3)
        delta = diffuse(K, offset, 1) * mask[:, None]
        loss, g, _ = grad(v + delta, f, [(*data[0], *lights)], clip=12, grazing=True)
        return loss + 80 * (y * y).sum(), diffuse(K.T, g * mask[:, None], 1)[
            mask
        ].ravel() + 160 * y

    result = minimize(
        objective,
        np.zeros(mask.sum() * 3),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": steps, "maxcor": 5},
    )
    offset = np.zeros_like(v)
    offset[mask] = result.x.reshape(-1, 3)
    delta = diffuse(K, offset, 1) * mask[:, None]
    x = preserve(v, v + delta, f, mask)
    x, info = guard(obj.vertices, x / 96, f)
    return Mesh(x, f), info


def detect(vs):
    views = {v.name: v for v in vs}
    ring = ["front", "left", "back", "right"]
    if (
        len(vs) != 5
        or set(views) != set(ring + ["top"])
        or any(v.mask.shape != (192, 192) for v in vs)
    ):
        raise ValueError("Requires five aligned 192 px clay views")
    options = [
        p
        for k, j in zip(ring, ring[1:] + ring[:1])
        for p in proposals(views[k], views[j])
    ]
    if len(options) != 1:
        raise ValueError("No unambiguous tilted inset")
    return options[0]


def refine(m, vs):
    if m.colors is not None:
        raise ValueError("Expected unpainted clay")
    p = detect(vs)
    vs = sorted(vs, key=lambda v: v.name != p["view"])
    m = Mesh(m.vertices.astype("f").astype(float), m.faces.astype(np.int64))
    # A cutter must leave material between the proposed floor and the back.
    reverse = next(v for v in vs if np.dot(v.R[2], vs[0].R[2]) < -0.99)
    x0, r, t, h = p["rect"]
    far = -m.render(reverse.name, 192)[0][:, ::-1][t : h + 1, x0 : r + 1]
    floor = (
        p["intercept"]
        - p["slope"] * np.arange(t, h + 1)[:, None]
        - p["depth"] * np.hypot(1, p["slope"])
    )
    if not np.all(floor - far > 2):
        raise ValueError("Insufficient wall thickness")
    raw = carve(m, vs[0], p)
    obj, second = polish(m, raw, vs, p)
    obj = lock(raw, obj, vs)
    x, final = guard(raw.vertices, obj.vertices, raw.faces)
    obj = Mesh(x, raw.faces)
    if any((b & ~a).any() for a, b in zip(errors(m, vs), errors(obj, vs))):
        raise ValueError("New silhouette errors")
    # Sharp occlusion boundaries can raise the photometric error even when
    # the two-lobe estimate agrees with the new floor. Limit that tradeoff.
    old, new = measure(m, vs), measure(obj, vs)
    rim_pixels = 8 * (r - x0 + h - t)
    if not new - old < 14 * rim_pixels:
        raise ValueError("Excessive shading change")
    z = obj.render(vs[0].name, 192)[0][t : h + 1, x0 : r + 1]
    if not np.isfinite(z).all() or np.percentile(abs(z - floor), 95) > 1:
        raise ValueError("Inconsistent inset floor")
    return obj, dict(
        selected=True,
        **p,
        photo_before=old,
        photo_after=new,
        checks=[second, final],
    )
