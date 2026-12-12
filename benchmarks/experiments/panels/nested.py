"""Locate enclosed recesses containing discrete raised details in a depth map."""

import numpy as np
from scipy import ndimage as nd


def regions(z):
    # Sweep levels to find bounded basins with elevated islands.
    if not np.isfinite(z).any():
        return
    seen = []
    for level in np.arange(np.floor(z[np.isfinite(z)].max()) - 1, 0, -1):
        labels, _ = nd.label(z < level)
        for k, sl in enumerate(nd.find_objects(labels), 1):
            if min(i.stop - i.start for i in sl) < 19 or any(
                i.start < 3 or i.stop > 189 for i in sl
            ):
                continue
            a = labels[sl] == k
            if a.sum() < 400 or not np.isfinite(z[sl]).all():
                continue
            filled = nd.binary_fill_holes(a)
            if filled.mean() < 0.85:
                continue
            holes, n = nd.label(filled & ~a)
            boxes = []
            for j, part in enumerate(nd.find_objects(holes), 1):
                h = holes[part] == j
                if h.sum() < 26:
                    continue
                if h.mean() < 0.65 or min(h.shape) < 4:
                    break
                boxes.append(
                    tuple(
                        (s.start + r.start, s.stop + r.start) for s, r in zip(part, sl)
                    )
                )
            else:
                if not 2 <= len(boxes) <= 8:
                    continue
                center = np.array([(i.start + i.stop) / 2 for i in sl])
                if any(np.linalg.norm(center - t) < 6 for t in seen):
                    continue
                floor = np.median(z[sl][a])
                if level - floor < 1.1:
                    continue
                if any(
                    np.percentile(z[tuple(slice(*s) for s in box)], 80) < level + 0.5
                    for box in boxes
                ):
                    continue
                seen.append(center)
                yield level, sl, boxes, floor


def describe(m, view, lighting):
    z = m.render(view.name, 192)[0]
    gray = view.rgb.mean(2)
    g = lighting[view.name][0]
    if abs(g[0]) < 20 or abs(g[1]) < 20:
        return
    for level, (sy, sx), boxes, floor in regions(z):
        if not view.mask[sy, sx].all():
            continue
        u = (sx.start + sx.stop - 1) / 2
        v = (sy.start + sy.stop - 1) / 2
        a = (sx.stop - sx.start) / 2
        b = (sy.stop - sy.start) / 2
        yy, xx = np.indices(z.shape)
        x = (xx - u) * np.sign(g[0])
        y = (v - yy) * np.sign(g[1])
        edges = []
        for p, q, w, h in [(x, y, a, b), (y, x, b, a)]:
            strip = abs(q) < 0.55 * h

            def profile(arr, sign=1, w=w, p=p, strip=strip):
                return np.array(
                    [
                        np.median(arr[strip & (abs(sign * p - w - i + 0.5) < 0.1)])
                        for i in range(-9, 4)
                    ]
                )

            dark = profile(gray)
            bright = profile(gray, -1)
            ambient = g[2] + g[3]
            if dark[6:11].min() > ambient - 35 or bright[4:11].max() < ambient + 6:
                break
            border = np.r_[profile(z)[10:], profile(z, -1)[10:]]
            if not np.isfinite(border).all() or np.min(border) < floor + 2:
                break
            edges.append((np.median(border), np.sum(dark[:10] < ambient - 6)))
        if len(edges) != 2:
            continue
        outer = np.mean([e[0] for e in edges])
        r = np.clip(np.mean([e[1] for e in edges]) - 1, 3, 8)
        if not 2 < outer - floor < 14:
            continue
        parts = []
        for (y0, y1), (x0, x1) in boxes:
            center = np.percentile(z[y0:y1, x0:x1], 85)
            if not 2.5 < center - floor < 12:
                break
            parts.append(
                [
                    (x0 + x1 - 1) / 2,
                    (y0 + y1 - 1) / 2,
                    (x1 - x0) / 2,
                    (y1 - y0) / 2,
                    center - floor,
                ]
            )
        if len(parts) == len(boxes):
            yield dict(
                u=u,
                v=v,
                width=a,
                height=b,
                outer=outer,
                bevel=r,
                depth=max(outer - floor, 1.25 * r),
                parts=parts,
                slope=0,
            )


def carve(m, view, p):
    from body_field import native, shell
    from skimage.measure import marching_cubes

    from viewsculpt import Mesh

    w, h, d = p["width"], p["height"], p["depth"]
    x, y, z = [
        np.arange(-np.ceil(t) - 3, np.ceil(t) + 4, dtype="f") for t in (w, h, d + 6)
    ]
    x, y, z = x[:, None, None], y[None, :, None], z[None, None, :]

    def box(u, v, k, a, b, c, r):
        return (
            np.sqrt(
                sum(
                    np.maximum(0, np.abs(i - j) - s + r) ** 2
                    for i, j, s in [(x, u, a), (y, v, b), (z, k, c)]
                )
            )
            - r
        )

    sdf = box(0, 0, (d + 6) / 2, w, h, (d + 6) / 2, p["bevel"])
    for u, v, a, b, t in p["parts"]:
        r = min(a, b, t, 0.8 * p["bevel"])
        extra = min(1.7, r * 0.4)
        sdf = np.maximum(
            sdf, -box(u - p["u"], p["v"] - v, t - 7, a + extra, b + extra, 7, r)
        )
    f = nd.gaussian_filter(sdf, 0.68)
    verts, faces, *_ = marching_cubes(f, 0, allow_degenerate=False)
    verts = (
        verts
        - (np.array(f.shape) - 1) / 2
        + [p["u"] - 95.5, 95.5 - p["v"], p["outer"] - d]
    )
    verts = verts @ view.R / 96
    a, b, c = verts[faces.T]
    if (a * np.cross(b, c)).sum() < 0:
        faces = faces[:, ::-1].copy()
    # Lift the interior before subtraction to remove dents below the new floor.
    a, b, c = (m.vertices @ view.R.T * 96).T
    margin = np.minimum(w - abs(a + 95.5 - p["u"]), h - abs(95.5 - b - p["v"]))
    lift = np.clip((margin - 1) / 4, 0, 1) * np.clip((c - p["outer"] + d + 8) / 7, 0, 1)
    lift *= np.clip((p["outer"] + 3 - c) / 3, 0, 1)
    m = Mesh(m.vertices + lift[:, None] * view.R[2] * min(d * 0.2, 1.3) / 96, m.faces)
    return shell((native(m) - native(Mesh(verts, faces))).simplify(1e-5))


def process(path, views, dest, expected):
    """Choose a cut by fixed-light residual and reopened geometry alone."""
    import json

    from lamp import lights
    from lod_repair import decimate
    from plane_cut import polish
    from warp_build import Mesh, fix, loss, masks, supported, verify

    dest.mkdir(parents=True)
    m = Mesh.load(path)
    lighting = lights(m, views)
    proposals = [(v, p) for v in views for p in describe(m, v, lighting)]
    record = dict(count=len(proposals), trials=[], selected=None)

    def finish():
        (dest / "decision.json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
        return dest / record["selected"] if record["selected"] else path

    if len(proposals) != 1:
        return finish()
    view, p = proposals[0]
    record.update(view=view.name, params=p)
    base = loss(m, views, lighting)
    before = masks(m, views)
    depths = sorted({max(p["depth"], p["bevel"] * scale) for scale in (1.25, 1.6, 2)})
    for depth in depths:
        for shrink in (0, 1):
            q = dict(
                p, width=p["width"] - shrink, height=p["height"] - shrink, depth=depth
            )
            file = dest / f"trial-{len(record['trials'])}.glb"
            row = dict(depth=depth, shrink=shrink, file=file.name)
            record["trials"].append(row)
            try:
                obj = carve(m, view, q)
                if len(obj.faces) > 80000:
                    obj = decimate(obj, 80000)
                obj = fix(obj)[0]
                model = fix(polish(obj, views, q, view, steps=35, light=lighting))[0]
                model.save(file)
                model = Mesh.load(file)
                row["checks"] = verify(model, expected)
                gain = base - loss(model, views, lighting)
                if not np.isfinite(gain).all():
                    raise ValueError("Nonfinite gain")
                row.update(
                    gain=gain.tolist(),
                    accepted=supported(gain, before, masks(model, views)),
                )
            except ValueError as e:
                row["reason"] = str(e)[:160]
    record["selected"] = choose(record["trials"])
    return finish()


def choose(rows):
    # Frontal shading barely constrains vertical wall length. Prefer the
    # shallower cut for gains within 7.5 percent of the strongest trial.
    valid = [r for r in rows if r.get("accepted")]
    if not valid:
        return None
    best = max(sum(r["gain"]) for r in valid)
    close = [r for r in valid if sum(r["gain"]) >= 0.925 * best]
    return min(close, key=lambda r: (r["depth"], -sum(r["gain"])))["file"]
