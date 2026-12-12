"""Test a narrow interruption of a periodic sweep against the original views."""

import numpy as np
import trimesh
from scipy import ndimage as nd

from ..fusion.clay import measure
from ..fusion.clay_math import fragments
from ..fusion.sweep import illumination
from ..mesh import Mesh
from ..mesh.surface import guard


def evidence(obj, vs):
    n = len(vs[0].mask)
    cache = []
    data, _, (lit, dark) = illumination(obj, vs)
    hits = np.zeros(256)
    for v, (_, img, mask) in zip(vs, data, strict=True):
        ids, _, _ = fragments(obj.vertices @ v.R.T * (n / 2), obj.faces, n)
        _, p = obj.render(v.name, n)
        valid = mask & (ids >= 0)
        delta = img - np.maximum(p @ lit[:3] + lit[3], p @ dark[:3] + dark[3])
        err = abs(delta)
        cache.append((valid & (err > 20), delta, img))
        i = obj.faces[ids[valid], 0] // 64
        hits += np.bincount(i, weights=np.maximum(0, err[valid] - 20), minlength=256)
    i = np.argmax(hits + np.roll(hits, 1) + np.roll(hits, -1))
    return i, cache, lit, dark


def cut(obj, c, g, parallel=False):
    """Trim an interval of a 256 by 64 periodic sweep and close both ends.
    A narrow rim preserves the normal discontinuity at each end face.
    """
    coords = obj.vertices.reshape(256, 64, 3)
    span = np.linspace(c + g / 2, c + 256 - g / 2, 256)
    low = np.floor(span).astype(int)
    w = (span - low)[:, None, None]
    rings = coords[low % 256] * (1 - w) + coords[(low + 1) % 256] * w
    if parallel:
        # A planar saw cut leaves parallel caps. Move only the two end
        # sections along the local path direction to remove their bevel.
        direction = rings[0].mean(0) - rings[-1].mean(0)
        direction = direction / max(np.linalg.norm(direction), 1e-9)
        for i in [0, -1]:
            delta = (rings[i] - rings[i].mean(0)) @ direction
            rings[i] -= delta[:, None] * direction
    ends = rings[[0, -1]]
    centers = ends.mean(1, keepdims=True)
    rim = centers + 0.99 * (ends - centers)
    v = np.concatenate([rings.reshape(-1, 3), rim.reshape(-1, 3), centers[:, 0]])
    i = np.arange(255 * 64).reshape(255, 64)
    j = np.roll(i, -1, 1)
    f = np.stack([i, j, i + 64, i + 64, j, j + 64], 2).reshape(-1, 3)
    for end in [0, 1]:
        a = np.arange(64) + end * 255 * 64
        b = np.roll(a, -1)
        d = np.arange(64) + (256 + end) * 64
        e = np.roll(d, -1)
        center = np.full_like(a, len(v) - 2 + end)
        cap = np.stack([b, a, d, b, d, e, e, d, center], 1).reshape(-1, 3)
        f = np.vstack([f, cap[:, ::-1] if end else cap])
    return Mesh(v, f)


def attempt(obj, vs, aa=1, parallel=False):
    n = len(vs[0].mask)
    if obj.vertices.shape != (256 * 64, 3):
        raise ValueError("Need a single periodic sweep")
    c, cache, lit, dark = evidence(obj, vs)
    # A missing segment can expose the lit end face on one side and shadow
    # on the other. A stripe or a cast shadow alone often has only one sign.
    signed = np.array(
        [[np.sum(use & (d > 0)), np.sum(use & (d < 0))] for use, d, _ in cache]
    )
    if signed.sum(0).min() < max(5, n // 20):
        raise ValueError("Unilateral residuals")

    def local(m):
        counts = []
        for v, (use, d, img) in zip(vs, cache, strict=True):
            if not use.any():
                counts.append((0.0, 0.0, 0.0, 0.0))
                continue
            z, p = m.render(v.name, n * aa)
            if aa == 1:
                pred = np.maximum(
                    p[use] @ lit[:3] + lit[3], p[use] @ dark[:3] + dark[3]
                )
                visible = np.isfinite(z[use])
            else:
                sub = p.reshape(n, aa, n, aa, 3).transpose(0, 2, 1, 3, 4)[use]
                good = np.isfinite(z.reshape(n, aa, n, aa).transpose(0, 2, 1, 3)[use])
                value = np.maximum(sub @ lit[:3] + lit[3], sub @ dark[:3] + dark[3])
                pred = (value * good).sum((1, 2)) / np.maximum(1, good.sum((1, 2)))
                visible = good.any((1, 2))
            err = np.where(visible, abs(img[use] - pred), 100)
            original = np.minimum(80, abs(d[use]))
            gain = original - np.minimum(80, err)
            counts.append(
                (
                    gain.sum(),
                    original.sum(),
                    gain[d[use] > 0].sum(),
                    gain[d[use] < 0].sum(),
                )
            )
        return np.asarray(counts)

    chosen = None
    best = 0
    for offsets, widths in [
        (np.arange(-3, 3.01, 0.5), [1, 2, 3, 4]),
        (np.arange(-0.4, 0.41, 0.1), None),
    ]:
        if widths is None:
            if chosen is None:
                raise ValueError("No supported interval")
            c, g = chosen
            widths = np.arange(g - 0.5, g + 0.51, 0.25)
        for dc in offsets:
            for width in widths:
                candidate = cut(obj, c + dc, width, parallel)
                gains = local(candidate)
                total = gains[:, 0].sum()
                if total > best:
                    best = total
                    chosen = (float(c + dc), float(width))
                    report = gains
    trial = cut(obj, *chosen, parallel)
    v, _ = guard(trial.vertices, trial.vertices, trial.faces)
    m = Mesh(v, trial.faces)
    t = trimesh.Trimesh(v, m.faces, process=False)
    if not t.is_volume or t.euler_number != 2 or t.body_count != 1:
        raise ValueError("Invalid sweep ends")
    info = dict(
        center=chosen[0],
        width=chosen[1],
        gain=report[:, 0].tolist(),
        fraction=float(best / report[:, 1].sum()),
        signed=report[:, 2:].sum(0).tolist(),
        before=measure(obj, vs),
        after=measure(m, vs),
    )
    return m, info


def _regions(m, vs, aa):
    n = len(vs[0].mask)
    _, _, (lit, dark) = illumination(m, vs)
    counts = []
    for v in vs:
        z, p = m.render(v.name, n * aa)
        mask = nd.binary_erosion(v.mask)
        pred = np.maximum(p @ lit[:3] + lit[3], p @ dark[:3] + dark[3])
        a = np.isfinite(z)

        def pool(x):
            return x.reshape(n, aa, n, aa).sum((1, 3))

        pred = pool(a * pred) / np.maximum(1, pool(a))
        err = abs(pred - v.rgb.mean(2))
        regions = nd.label(
            mask & (pool(a) > 0) & (err > 28), structure=np.ones((3, 3))
        )[0]
        counts.append(int(np.bincount(regions.ravel())[1:].max(initial=0)))
    return counts


def validate(info, views):
    # Both bright and dark errors should shrink. Opposing cameras count
    # as only one supporting axis. Keep narrow painted stripes intact.
    gains = info["gain"]
    axes = {abs(v.R[2]).argmax() for v, g in zip(views, gains, strict=True) if g > 100}
    return (
        len(axes) >= 2
        and min(gains) > -0.05 * sum(gains)
        and min(info["signed"]) > 0.06 * sum(gains)
        and info["fraction"] > 0.5
        and info["after"] < 0.9 * info["before"]
    )


def resolve(obj, views):
    """Only retry ambiguous candidates. Each fit must explain every camera."""
    from ..fusion.sweep import coverage

    for rate, parallel in [(1, False), (2, False), (1, True)]:
        trial, report = attempt(obj, views, rate, parallel)
        if not validate(report, views):
            if min(report["signed"]) <= 0:
                break
            continue
        iou = coverage(trial, views)
        if min(iou) < 0.98 or np.mean(iou) < 0.99:
            continue
        for aa in [1, 2]:
            counts = _regions(trial, views, aa)
            if max(counts) < max(6, len(views[0].mask) // 20):
                report.update(
                    samples_per_axis=aa,
                    fit_samples_per_axis=rate,
                    parallel_caps=parallel,
                )
                return trial, report, iou, counts
    raise ValueError("No consistent evidence for a gap")
