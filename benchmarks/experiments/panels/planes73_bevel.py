"""Independent Lambertian bevel trial, with explicit calibrated ambient fraction."""

from planes73_cases import Mesh, c, np, root
from planes73_trial import measure
from scipy import ndimage as nd

from viewsculpt.contour import errors, lock
from viewsculpt.grip import preserve
from viewsculpt.planar import supported
from viewsculpt.surface import guard


def estimate(rgb, mask, ambient_fraction, light_x):
    lum = rgb.astype(float).mean(2)
    flat = np.median(lum[mask])
    ambient = flat * ambient_fraction
    ring = (abs(lum - flat) > 3) & mask
    regions, num = nd.label(ring)
    if num != 1:
        return
    ((rows, cols),) = nd.find_objects(regions)
    r = ring[rows, cols]
    height, width = r.shape
    w = np.array(
        [
            r[height // 2, : width // 2].sum(),
            r[height // 2, width // 2 :].sum(),
            r[: height // 2, width // 2].sum(),
            r[height // 2 :, width // 2].sum(),
        ]
    )
    if w.min() < 3 or np.ptp(w) > 1 or min(width, height) < 4 * w.max():
        return
    step = int(np.median(w))
    outer = lum[rows, cols]
    edges = [
        outer[height // 2, :step],
        outer[height // 2, -step:],
        outer[:step, width // 2],
        outer[-step:, width // 2],
    ]
    levels = np.array([np.median(e) for e in edges])
    if min(levels) < ambient + 2 or abs(levels[0] - levels[1]) < 4:
        return
    if abs(sum(levels[:2]) - sum(levels[2:])) > 3:
        return
    cosine = (levels.mean() - ambient) / (flat - ambient)
    if not 0.4 < cosine < 0.995:
        return
    h = step * np.tan(np.arccos(cosine)) * np.sign((levels[1] - levels[0]) * light_x)
    return rows, cols, step, h


def fit(m, vs, ambient_fraction, light_x):
    front = next(v for v in vs if v.name == "front")
    data = estimate(front.rgb, front.mask, ambient_fraction, light_x)
    if not data:
        return
    rows, cols, w, h = data
    n = len(front.mask)
    # A raised insert may hide the center of the base plane in a side view.
    planes = list(supported(vs, 2, 1))
    if not planes:
        return
    base = max(
        planes,
        key=lambda p: sum(b - a for spans in p[1].values() for a, b in set(spans)),
    )[0]
    v = m.vertices * n / 2
    x, y, z = v.T
    u = x + n / 2
    t = n / 2 - y
    level = np.minimum.reduce(
        [u - cols.start, cols.stop - u, t - rows.start, rows.stop - t]
    )
    goal = base + h * np.clip(level / w, 0, 1)
    move = (level > -5) & (abs(z - base) < abs(h) + 6)
    trial = v.copy()
    trial[move, 2] += np.clip((level[move] + 5) / 4, 0, 1) * (goal[move] - z[move])
    trial = preserve(v, trial, m.faces, move)
    b = lock(m, Mesh(trial * 2 / n, m.faces), vs)
    p, _ = guard(m.vertices, b.vertices, m.faces)
    cand = Mesh(p, m.faces)
    if any((a & ~b).any() for a, b in zip(errors(cand, vs), errors(m, vs))):
        return
    return cand, h


if __name__ == "__main__":
    for tag in ["Inset", "Raised", "Pocket", "Solid", "Cap", "Hollow"]:
        p = root / tag
        m = Mesh.load(p / "revised.glb")
        vs = c.viewsculpt.prepare(c.images(tag), 192, aligned=True)
        sol = fit(m, vs, 0.28 / (0.28 + 0.7 * 0.66), -0.58)
        if not sol:
            print(tag, "abstain", flush=True)
            continue
        b, h = sol
        b.save(p / "bevel.glb")
        ref = Mesh.load(p / "truth.glb")
        print(
            tag,
            h,
            "center",
            *[round(t.render("front", 192)[0][96, 96], 3) for t in (ref, m, b)],
            measure(ref, b).round(3),
            flush=True,
        )
        c.score.root = root
        c.score.audit(tag, "bevel")
