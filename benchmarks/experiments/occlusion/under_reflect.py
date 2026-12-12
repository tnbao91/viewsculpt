"""Use visible outer halves to limit overfilled inner surfaces at ground level."""

import numpy as np
from body_mirror import ramp
from lod_repair import fix
from scipy import ndimage as nd
from scipy.sparse import coo_matrix, diags
from under_fair import support
from under_hidden import coverage

from viewsculpt import Mesh
from viewsculpt.mesh import normals


def reflect(m, profile, views, extent=1, mode="upper", steps=5, sigma=1.0, relax=0):
    v = m.vertices * 96
    f = m.faces
    n = normals(v, f)
    x, down, z = v[:, 0], -v[:, 1], v[:, 2]
    c = np.array(profile["x"]) - 95.5
    a, b, floor = profile["a"], profile["b"], profile["floor"]
    hand = np.argmin(abs(x[:, None] - c), axis=1)
    t = (x - c[hand]) * (1 - 2 * hand)
    depth = m.render("bottom", 384)[0] / 2
    # Damp influence of depth jumps on the silhouette, avoid infinite values.
    dep = np.maximum(depth, floor - 13)
    sm = nd.gaussian_filter(dep, 2 * sigma)

    def sample(xx):
        return nd.map_coordinates(sm, [191.5 - 2 * z, 191.5 + 2 * xx], order=1)

    outer = sample(2 * c[hand] - x)
    same = sample(x)
    other = sample(c.sum() - x)
    source = 0.5 * (outer + sample(x + c[1 - hand] - c[hand]))
    target = (
        np.minimum((same + other) * 0.5, source)
        if mode == "upper"
        else np.mean([same, other, source, source], axis=0)
    )
    mask = (
        ramp((floor * -1 + down + 14) / 7)
        * ramp((t + 1.5) / 5)
        * ramp((a * 1.3 - t) / 4)
    )
    mask *= ramp((b * 1.3 - abs(z + 95.5 - profile["z"])) / 5)
    vis = coverage(m, views)
    mask *= support(m) * ramp((0.87 - vis) / 0.67) * ramp((0.09 - n[:, 1]) / 0.43)
    d = mask * np.clip(target - down, -4, 4)
    i = f.ravel()
    j = np.roll(f, 1, axis=1).ravel()
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    M = diags(1 / np.maximum(adj.sum(1).A1, 1)) @ adj
    delta = d.copy()
    for _ in range(steps):
        delta = 0.22 * d + 0.78 * (M @ delta)
    if relax:
        from scipy.sparse import eye
        from scipy.sparse.linalg import spsolve

        active = (
            (down > floor - 18)
            & (abs(z + 95.5 - profile["z"]) < b * 1.45)
            & (abs(t) < a * 1.35)
        )
        L = eye(len(v), format="csr") - M
        K = L[:, active]
        weights = 0.2 + 0.8 * mask + vis**2 * 3
        delta[:] = 0
        delta[active] = spsolve(
            (diags(weights[active]) + relax * K.T @ K).tocsc(), d[active]
        )
    dv = np.zeros_like(v)
    dv[:, 1] = -extent * delta * (1 if relax else ramp(mask * 2.5))

    def cross(q):
        a, b, c = q[f.T]
        return np.cross(b - a, c - a)

    ref = cross(v)
    for k in range(24):
        bad = (cross(v + dv) * ref).sum(1) < 0.13 * (ref**2).sum(1)
        if not bad.any():
            break
        dv[np.unique(f[bad])] *= 0.5 if k < 4 else 0
    else:
        raise ValueError("Flips")
    return fix(Mesh((v + dv) / 96, f))[0]


if __name__ == "__main__":
    import json

    from fusion_report import summarize
    from inverse import calibrate
    from lod_repair import validate
    from under_eval import bottom, dest, inputs, truth
    from under_hidden import fair
    from under_select import stats

    from audit import plot

    m, views = inputs("otter")
    p = json.loads((dest / "fits.json").read_text())["otter"]["profile"]
    gt = truth("otter")
    light = calibrate(m, views, True)[0][-2:]
    models = {"target": gt, "prior": m}
    for label, kwargs in [
        ("mirror", {}),
        ("more", dict(extent=1.5, sigma=0.6)),
        ("mean", dict(mode="mean")),
        ("smooth", dict(extent=1.3)),
    ]:
        q = reflect(m, p, views, **kwargs)
        if label == "smooth":
            q = fair(q, coverage(q, views), 32, 0.68, "implicit")
        validate(q, 2)
        q.save(dest / ("otter-" + label + ".glb"))
        models[label] = q
    for name, q in models.items():
        if name == "target":
            continue
        r = stats(q, views, light)
        b = bottom(q, gt)
        g = summarize(q, gt)
        print(
            name,
            round(sum(r["loss"])),
            *[
                round(float(a), 4)
                for a in [
                    g["iou"],
                    g["depth_mae"],
                    g["normal_deg"],
                    b["base_z"],
                    b["base_angle"],
                    b["bottom_angle"],
                ]
            ],
            flush=True,
        )
    plot(
        "underside/reflect.png",
        {
            k: Mesh((v.vertices - [0, -0.7, 0.12]) * 1.84, v.faces)
            for k, v in models.items()
        },
        ["bottom", "front", 60],
    )
