"""Local fairing for the seam of a detected inset."""

import numpy as np
from scipy.sparse import coo_matrix, diags

from viewsculpt import Mesh


def weights(m, view, p):
    x, y, z = (m.vertices @ view.R.T * 96).T
    x = x + 95.5 - p["u"]
    y = y - 95.5 + p["v"]
    dist = np.maximum(abs(x) - p["width"], abs(y) - p["height"])
    vertical = z - p["outer"] - p["slope"] * y
    return (
        np.clip((0.65 - vertical) / 0.45, 0, 1)
        * np.clip((2.1 - dist) / 1.5, 0, 1)
        * np.clip((dist + 3.8) / 2, 0, 1)
        * np.clip((5 - abs(vertical)) / 3, 0, 1)
    )


def smooth(m, view, p, steps=4, reverse=0.1):
    v = m.vertices * 96
    f = m.faces
    w = weights(m, view, p)[:, None]
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v), len(v))).tocsr()
    W = diags(1 / np.maximum(adj.sum(1).A1, 1)) @ adj
    for _ in range(steps):
        v += 0.5 * w * (W @ v - v)
        v -= reverse * w * (W @ v - v)
    return Mesh(v / 96, f)


def resample(m, view, p, size, interior=False):
    import pymeshlab as pm
    from lod_repair import meshlab

    s = meshlab(m)
    inside = weights(m, view, p)[m.faces] > 0
    flag = inside.all(1) if interior else inside.any(1)
    s.current_mesh().add_face_custom_scalar_attribute(flag.astype(float), "band")
    s.compute_selection_by_condition_per_face(condselect="band > 0")
    if flag.sum() < 10 or s.current_mesh().selected_face_number() != flag.sum():
        raise ValueError("Invalid local remeshing selection")
    s.meshing_isotropic_explicit_remeshing(
        iterations=5,
        selectedonly=True,
        targetlen=pm.PureValue(size / 96),
        featuredeg=160,
        reprojectflag=True,
    )
    return Mesh(s.current_mesh().vertex_matrix(), s.current_mesh().face_matrix())


def adjust(obj, views, view, p, light, steps=20):
    from inverse import optimize

    return optimize(
        obj,
        views,
        steps=steps,
        rate=0.055,
        tether=0.001,
        pooled=True,
        mobility=weights(obj, view, p),
        grazing=True,
        radius=3,
        light_override=light,
    )


def proposal(path):
    import json

    if path.parent.name not in ("nested", "planes"):
        return None
    file = path.parent / "decision.json"
    if not file.is_file():
        return None
    record = json.loads(file.read_text())
    if record.get("selected") != path.name:
        return None
    if path.parent.name == "nested":
        row = next(r for r in record["trials"] if r["file"] == path.name)
        p = record["params"].copy()
        for k in ("width", "height"):
            p[k] -= row["shrink"]
        return record["view"], p
    if path.name == "recess.glb":
        entry = record["pocket"]
        return entry["view"], entry["params"]


def quality(before, after, gain, index, overlap):
    # Sample the rim at 4x. Keep the other cameras and all silhouettes stable.
    if not np.isfinite(np.r_[before, after, gain]).all():
        return None
    if (
        not overlap
        or gain.sum() <= 0
        or gain[index] <= 0
        or np.min(np.delete(gain, index)) < -5
    ):
        return None
    if after[0] >= before[0] or after[1] >= before[1]:
        return None
    if after[2] >= 0.8 * before[2] or after[3] >= 0.9 * before[3]:
        return None
    return float(np.mean(after / before))


def process(path, views, dest, expected, params=None):
    import json

    from rim_line import align
    from rim_signal import signal, waviness
    from warp_build import fix, lights, loss, verify

    params = params or proposal(path)
    if params is None:
        return path
    name, p = params
    index = next(i for i, a in enumerate(views) if a.name == name)
    view = views[index]
    m = Mesh.load(path)
    light = lights(m, views)
    base = loss(m, views, light)
    before = signal(m, view, p, light)
    orig = [np.isfinite(m.render(v.name, 192)[0]) for v in views]
    dest.mkdir(parents=True)
    record = dict(source=path.name, before=before.tolist(), trials=[], selected=None)
    record["waviness"] = waviness(m, view, p)
    best = np.inf
    for size, steps, n, interior in [
        (1.1, 3, 35, False),
        (1.25, 2, 45, False),
        (1.0, 2, 48, False),
        (1.3, 4, 70, True),
    ]:
        if interior and record["selected"]:
            break
        file = dest / f"rim-{size}.glb"
        row = dict(size=size, steps=steps, iterations=n, interior=interior)
        record["trials"].append(row)
        try:
            r = resample(m, view, p, size, interior)
            if len(r.faces) > 80000:
                raise ValueError("Above face budget")
            r = fix(smooth(r, view, p, steps), steps=4)[0]
            r = fix(adjust(r, views, view, p, light, n), steps=4)[0]
            r = fix(align(r, view, p, 0.65), steps=3)[0]
            r = fix(adjust(r, views, view, p, light, 14), steps=3)[0]
            r.save(file)
            r = Mesh.load(file)
            row["checks"] = verify(r, expected)
            gain = base - loss(r, views, light)
            after = signal(r, view, p, light)
            overlap = all(
                np.array_equal(mask, np.isfinite(r.render(v.name, 192)[0]))
                for mask, v in zip(orig, views, strict=True)
            )
            rank = quality(before, after, gain, index, overlap)
            row["waviness"] = waviness(r, view, p)
            if (
                row["waviness"] is None
                or record["waviness"] is None
                or row["waviness"] >= record["waviness"]
            ):
                rank = None
            row.update(
                after=after.tolist(), gain=gain.tolist(), same_masks=overlap, rank=rank
            )
            if rank is not None and rank < best:
                record["selected"] = file.name
                best = rank
        except (ValueError, RuntimeError) as e:
            row["reason"] = str(e)[:140]
    (dest / "decision.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return dest / record["selected"] if record["selected"] else path
