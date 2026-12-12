"""Refine recessed controls without changing their spacing or replacing their shapes."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize

from ..fusion.clay import measure
from ..fusion.clay_math import fragments, grad
from ..fusion.sweep import illumination
from ..mesh import Mesh
from ..mesh.surface import guard
from ..refinement.detail import diffuse, diffusion
from .contour import errors, lock
from .grip import preserve


def stripes(active, g):
    lines = nd.binary_opening(active, structure=np.ones((24, 1)))
    for a, b in nd.find_objects(nd.label(lines)[0]):
        if b.stop - b.start > 7:
            continue
        j = int(np.argmin(np.median(g[a, b], 0)) + b.start)
        yield j, a.start, a.stop


def edges(g, mask):
    if mask.sum() < 1200:
        return
    base = np.median(g[mask])
    active = (g < base - 42) & nd.binary_erosion(mask, iterations=6)
    horizontal = list(stripes(active.T, g.T))
    for x, y0, end in stripes(active, g):
        for y, x0, right in horizontal:
            if abs(x - x0) > 3 or abs(y - y0) > 3:
                continue
            if min(x, y, 192 - end, 192 - right) < 7:
                continue
            box = []
            width = []
            for arr, a, b, lo, hi in [(g, x, right, y, end), (g.T, y, end, x, right)]:
                rows = slice(lo + 6, hi - 6)
                dark = np.median(arr[rows, a - 3 : a + 11], axis=0)
                bright = np.median(arr[rows, b - 7 : b + 7], axis=0)
                # Both sides of a steep inner wall have a highlight, separated by a trough.
                k = min(
                    range(3, 11),
                    key=lambda i: 2 * bright[i] - bright[i - 1] - bright[i + 1],
                )
                if (
                    min(bright[k - 1], bright[k + 1]) - bright[k] < 3
                    or bright[k] < base - 18
                    or bright.max() < base + 5
                ):
                    break
                if dark[3] > base - 35 or dark[2] - dark[3] > 0.32 * (base - dark[3]):
                    break
                width.append(int(np.argmax(dark[3:] > base - 2)))
                box.extend([a, b - 7 + k])
            if (
                len(box) != 4
                or min(width) < 4
                or max(width) > 9
                or abs(width[0] - width[1]) > 1
            ):
                continue
            yield box, float(np.mean(width))


def detect(m, vs):
    if (
        len(vs) != 5
        or {v.name for v in vs} != {"front", "back", "left", "right", "top"}
        or any(v.mask.shape != (192, 192) for v in vs)
    ):
        raise ValueError("Expected five registered clay views at 192 px")
    options = []
    for v in vs:
        if v.name == "top":
            continue
        g = v.rgb.mean(2)
        for box, width in edges(g, v.mask):
            a, b, c, d = box
            if not v.mask[c - 4 : d + 5, a - 4 : b + 5].all():
                continue
            z = m.render(v.name, 192)[0]
            if not np.isfinite(z[c - 4 : d + 5, a - 4 : b + 5]).all():
                continue
            outer = np.array(
                [np.median(z[c + 6 : d - 5, k]) for k in [a - 3, b + 3]]
                + [np.median(z[k, a + 6 : b - 5]) for k in [c - 3, d + 3]]
            )
            if np.ptp(outer) > 2:
                continue
            lip = float(np.median(outer))
            inside = z[c + 5 : d - 4, a + 5 : b - 4]
            floor = float(np.percentile(inside, 27))
            if not 2 < lip - floor < 10:
                continue
            islands = inside > floor + 0.55 * (lip - floor)
            parts = []
            for yy, xx in nd.find_objects(nd.label(islands)[0]):
                if min(yy.stop - yy.start, xx.stop - xx.start) < 5:
                    continue
                parts.append(
                    [
                        xx.start + a + 5,
                        xx.stop + a + 5,
                        yy.start + c + 5,
                        yy.stop + c + 5,
                    ]
                )
            if not 2 <= len(parts) <= 12:
                continue
            # Above the outer plane, another camera can see the buttons. Do
            # not translate those features or infer an unknown clearance.
            if np.percentile(inside, 99) > lip + 1.25:
                continue
            options.append(
                dict(
                    view=v.name, box=box, lip=lip, floor=floor, width=width, parts=parts
                )
            )
    if len(options) != 1:
        raise ValueError("No isolated inset with raised details")
    return options[0]


def polish(m, obj, vs, steps=48):
    data, _, lights = illumination(m, vs)
    v = obj.vertices * 96
    f = obj.faces
    mask = np.linalg.norm(m.vertices - obj.vertices, axis=1) > 1e-6
    K = diffusion(v, f)
    fixed = np.zeros(len(v), bool)
    for side in vs[1:]:
        ids = fragments(v @ side.R.T, f, 192)[0]
        fixed[f[ids[ids >= 0]]] = True
    for _ in range(4):
        mask = (K @ mask.astype(float)) > 0
    mask = mask & ~fixed
    if not mask.any():
        raise ValueError("Invisible recess")

    def objective(y):
        offset = np.zeros_like(v)
        offset[mask] = y.reshape(-1, 3)
        delta = diffuse(K, offset, 1) * mask[:, None]
        loss, g, _ = grad(v + delta, f, [(*data[0], *lights)], clip=8, grazing=True)
        return loss + 6 * (y * y).sum(), diffuse(K.T, g * mask[:, None], 1)[
            mask
        ].ravel() + 12 * y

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
    y = lock(obj, Mesh(x, f), vs)
    x, info = guard(obj.vertices, y.vertices, f)
    return Mesh(x, f)


def move(m, v, p, delta, level, w=1.2):
    a, b, c, d = p["box"]
    q = m.vertices @ v.R.T * 96
    x, y, z = q.T
    x = x + 95.5
    y = 95.5 - y
    dist = np.minimum.reduce([x - a + 0.5, b - x + 0.5, y - c + 0.5, d - y + 0.5])
    ramp = np.clip(dist / (2 * w) + 0.5, 0, 1)
    ramp = ramp**2 * (3 - 2 * ramp)
    amount = delta * ramp * np.clip((z - p["floor"] + 12) / 10, 0, 1)
    # Dampen residual ripples along the flat floor, leaving the caps free.
    err = z - p["floor"]
    flat = np.clip((dist - 1) / 4, 0, 1) * np.clip((1.6 - abs(err)) / 0.9, 0, 1)
    if level:
        amount += 0.65 * flat * err
    x = q.copy()
    x[:, 2] -= amount
    x = preserve(q, x, m.faces, amount > 0)
    x, info = guard(m.vertices, x @ v.R / 96, m.faces)
    return Mesh(x, m.faces)


def refine(m, vs):
    if m.colors is not None:
        raise ValueError("Expected unpainted clay")
    m = Mesh(m.vertices.astype("f").astype(float), m.faces.astype(np.int64))
    p = detect(m, vs)
    vs = sorted(vs, key=lambda v: v.name != p["view"])
    v = vs[0]
    a, b, c, d = p["box"]
    top = next(view for view in vs if view.name == "top")
    # Express the top silhouette in local (front depth, horizontal) axes.
    y, x = np.where(top.mask)
    coords = np.c_[x - 95.5, np.zeros(len(y)), y - 95.5] @ v.R.T
    profile = np.full(192, -np.inf)
    np.maximum.at(profile, (coords[:, 0] + 95.5).astype(int), coords[:, 2] + 0.5)
    # A separate protrusion may obscure one projection. Every button
    # must lie behind the rim in at least one orthogonal silhouette.
    side = next(view for view in vs if view.name != "top" and view.R[0] @ v.R[2] > 0.99)
    row_depth = 96 - side.mask[:, ::-1].argmax(1)
    supported = abs(profile[a + 3 : b - 2] - p["lip"]) <= 1.5
    lateral = abs(row_depth[c + 3 : d - 2] - p["lip"]) <= 1.5
    if not (supported.all() or lateral.all()):
        raise ValueError("No unobstructed orthogonal rim profile")
    p["support"] = top.name if supported.all() else side.name
    far = next(view for view in vs if v.R[2] @ view.R[2] < -0.99)
    back = -m.render(far.name, 192)[0][:, ::-1][c : d + 1, a : b + 1]
    if not np.all(p["floor"] - back > 14):
        raise ValueError("Insufficient clearance behind controls")
    # Projected fillets constrain a plausible scale, not the straight wall length.
    before = p["lip"] - p["floor"]
    old = measure(m, vs)
    prior = m.render(v.name, 192)[0]
    history = []
    # Try a short straight section beyond the round-over. Retry with a
    # smaller displacement if re-rendering penalizes the longer wall.
    depths = [min(before + 4.5, max(1.4 * p["width"], before + 3)), 1.25 * p["width"]]
    if before >= depths[-1] - 1:
        raise ValueError("Floor already near the conservative estimate")
    for attempt, depth in enumerate(depths):
        delta = depth - before
        if not 1 < delta < 5:
            continue
        row = dict(assumed_depth=depth)
        history.append(row)
        try:
            obj = move(m, v, p, delta, attempt == 0)
            obj = polish(m, obj, vs)
            if any((y & ~x).any() for x, y in zip(errors(m, vs), errors(obj, vs))):
                raise ValueError("New mask errors")
            new = measure(obj, vs)
            row["photo"] = new
            if not new < old:
                raise ValueError("Shading error increased")
            actual = obj.render(v.name, 192)[0]
            shifts = []
            for i, j, k, h in p["parts"]:
                diff = prior[k:h, i:j] - actual[k:h, i:j]
                if not np.isfinite(diff).all() or abs(np.median(diff) - delta) > 0.4:
                    raise ValueError("Control moved independently")
                shifts.append(float(np.median(diff)))
            final_floor = float(np.percentile(actual[c + 5 : d - 4, a + 5 : b - 4], 27))
            if not abs(final_floor - (p["floor"] - delta)) < 0.8:
                raise ValueError("Floor shift inconsistent with controls")
        except (ValueError, np.linalg.LinAlgError) as exc:
            row["reason"] = str(exc)[:160]
            continue
        return obj, dict(
            selected=True,
            **p,
            depth_source="fillet_prior",
            depth_ambiguous=True,
            prior_depth=before,
            assumed_depth=depth,
            final_depth=p["lip"] - final_floor,
            photo_before=old,
            photo_after=new,
            button_shifts=shifts,
            trials=history,
        )
    return m, dict(
        selected=False,
        reason="No stable inset improvement",
        depth_ambiguous=True,
        **p,
        trials=history,
    )
