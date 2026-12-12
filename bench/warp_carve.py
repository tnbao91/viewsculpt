"""Optional geometric hypothesis for a visible circular opening with near-vertical walls."""

import json

import numpy as np
import trimesh
from body_build import verify
from body_field import native, shell
from edge_select import loss
from lamp import lights
from warp_build import masks, supported
from warp_cavity import profile

from viewsculpt import Mesh


def estimate(mesh, views, calibration=None):
    (x, y, r), a, t, e = profile(mesh, views, calibration)
    upright = (t >= 80) & (e < 6) & (a > 0.35 * r)
    runs = np.flatnonzero(np.diff(np.r_[False, upright, False])).reshape(-1, 2)
    if not len(runs):
        raise ValueError("no near-vertical inner wall")
    i, j = max(runs, key=lambda row: row[1] - row[0])
    if (
        j - i < 4
        or j + 3 >= len(a)
        or t[j:].min() > -25
        or np.median(abs(t[: i // 2])) > 16
    ):
        raise ValueError("incomplete rim")
    if np.mean(e[:j]) > 7:
        raise ValueError("not radial")
    inner, outer = a[i], a[j - 1]
    wall = r + 0.4 - outer
    if not 0.06 * r < wall < 0.38 * r:
        raise ValueError("uncertain wall thickness")
    z = mesh.render("top", 192)[0]
    yy, xx = np.indices(z.shape)
    radius = np.hypot(xx - x, yy - y)
    rim = z[(radius >= outer) & (radius <= r) & np.isfinite(z)]
    if not len(rim):
        raise ValueError("missing rim support")
    high = np.percentile(rim, 95)
    low = np.percentile(mesh.vertices[:, 1] * 96, 1)
    height = high - low
    if not 0.75 * r < height < 4 * r:
        raise ValueError("unlikely vessel proportions")
    # Use the outer height and constant wall thickness as a prior, never a measurement.
    floor = low + 1.25 * wall
    slope = np.rad2deg(np.arctan2(high - floor, outer - inner))
    if abs(slope - np.median(t[i:j])) > 5:
        raise ValueError("inconsistent wall angle")
    return dict(
        x=x - 95.5,
        z=y - 95.5,
        inner=inner,
        outer=outer,
        wall=wall,
        rim=high,
        base=low,
        floor=floor,
        tilt=slope,
    )


def carve(mesh, d):
    b = d["floor"]
    h = d["rim"]
    w = d["wall"]
    drop = d.get("drop", 0.8)
    inset = d.get("inset", 0.35)
    a, r = d["inner"], d["outer"]
    shape = trimesh.creation.revolve(
        np.array(
            [
                [0, b],
                [a - w * inset, b],
                [a, b + drop * w],
                [r, h - w * 0.45],
                [r + w * 0.09, h],
                [r + w * 0.09, h + 10],
                [0, h + 10],
            ]
        ),
        sections=144,
    )
    shape.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    )
    shape.apply_translation([d["x"], 0, d["z"]])
    return shell(
        (native(mesh) - native(Mesh(shape.vertices / 96, shape.faces))).simplify(1e-6)
    )


def process(path, views, dest, expected):
    dest.mkdir(parents=True)
    obj = Mesh.load(path)
    record = {"selected": False}
    try:
        light = lights(obj, views)
        d = estimate(obj, views, light)
        record["estimate"] = d
        m = carve(obj, d)
        from inverse import optimize

        x, y, z = m.vertices.T * 96
        mobility = (
            (np.hypot(x - d["x"], z - d["z"]) < d["inner"] + 0.1)
            & (y >= d["floor"] - 0.1)
            & (y < d["floor"] + d["wall"])
        )
        m = optimize(
            m,
            views,
            steps=36,
            rate=0.05,
            tether=0,
            pooled=True,
            mobility=mobility,
            grazing=True,
            radius=1,
        )
        p = dest / "carved.glb"
        m.save(p)
        new = Mesh.load(p)
        record["checks"] = verify(new, expected)
        gain = loss(obj, views, light) - loss(new, views, light)
        record["gain"] = gain.tolist()
        if gain[
            next(i for i, v in enumerate(views) if v.name == "top")
        ] > 0 and supported(gain, masks(obj, views), masks(new, views)):
            record["selected"] = True
    except ValueError as e:
        record["reason"] = str(e)
    (dest / "decision.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return dest / "carved.glb" if record["selected"] else path


if __name__ == "__main__":
    from filter_trial import review
    from transfer_review import samples
    from warp_objects import names, root

    from viewsculpt import prepare

    base = root / "mug"
    v = prepare({k: base / (k + ".png") for k in names}, 192, aligned=True)
    before = base / "build/candidate.glb"
    p = process(before, v, base / "proposal", 0)
    print((base / "proposal/decision.json").read_text())
    gt = Mesh.load(base / "truth.glb")
    refs = dict(samples(gt))
    for path in [before, p]:
        m = Mesh.load(path)
        print(path.name, review(m, refs), m.render("top", 192)[0][95, 81])
