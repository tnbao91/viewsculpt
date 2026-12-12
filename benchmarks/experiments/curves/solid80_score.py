import csv
import json

from link78_score import conflicts, samples, score, topology
from solid80 import Mesh, np, old, root, tags
from solid80_cases import cases
from solid80_hold import hold
from solid80_last import last
from solid80_new import new
from sweep79_score import angles, shapes

from viewsculpt.mesh import rotation

dst = root / "release"
angles.update({k: v[-1] for k, v in shapes.items()})
angles.update({k: v[-2] for k, v in cases.items()})
alltags = tags + list(dict.fromkeys([*cases, *new, *hold, *last]))


def paths(t):
    folder = old / t if t in tags else root / t
    base = folder / ("ship.glb" if t in tags else "base.glb")
    out = root / t / "ship.glb"
    info = (
        json.loads((root / t / "ship.json").read_text()).get("links", {}).get("profile")
    )
    if t in tags and info is None:
        out = base
    assert out.is_file()
    return [folder / "truth.glb", base, out]


def thickness(m, t):
    v = Mesh(m.vertices @ rotation(-angles[t]).T, m.faces)
    return v.render("front", 192)[0] + v.render("back", 192)[0][:, ::-1]


def measure(t):
    ref, a, b = paths(t)
    m = Mesh.load(ref)
    gt = list(samples(m))[5:]
    thick = thickness(m, t)
    mask = np.isfinite(thick)
    y0 = np.flatnonzero(mask.any(1))[0]
    w = mask[y0 : y0 + 20].sum(1).max()
    end = y0 + 12 + np.flatnonzero(mask[y0 + 12 :].sum(1) < 0.45 * w)[0]
    y, x = np.indices(mask.shape)
    patch = (
        mask
        & (abs(x - 96) < 0.30 * w)
        & (y > y0 + 0.2 * (end - y0))
        & (y < end - 0.2 * (end - y0))
    )
    profile = (
        json.loads((root / t / "ship.json").read_text()).get("links", {}).get("profile")
    )
    results = []
    details = []
    for k, path in enumerate([a, b]):
        obj = Mesh.load(path)
        typ = topology(obj.vertices, obj.faces)
        assert not len(conflicts(obj.vertices, obj.faces)[0])
        local = []
        for i, ((name, truth), (_, q)) in enumerate(zip(gt, list(samples(obj))[5:])):
            v = score(truth, q)
            local.append([v["depth_mae"], v["iou"], v["normal_deg"]])
            details.append([t, k, name, *local[-1]])
        z = thickness(obj, t)
        ok = patch & np.isfinite(z)
        results.append(
            [
                t,
                k,
                int(bool(profile)),
                *typ,
                *np.mean(local, axis=0),
                thick[patch].mean(),
                z[ok].mean(),
                np.mean(abs(z[ok] - thick[ok])),
                ok.sum() / patch.sum(),
            ]
        )
    return results, details


if __name__ == "__main__":
    with (dst / "summary.csv").open("w") as f, (dst / "angles.csv").open("w") as g:
        w, q = csv.writer(f), csv.writer(g)
        w.writerow(
            [
                "tag",
                "mode",
                "fit",
                "parts",
                "handles",
                "depth",
                "iou",
                "normal",
                "truth",
                "actual",
                "error",
                "coverage",
            ]
        )
        q.writerow(["tag", "mode", "angle", "depth", "iou", "normal"])
        for t in alltags:
            rows, details = measure(t)
            print(t, *[np.round(r[5:11], 3) for r in rows], flush=True)
            w.writerows(rows)
            q.writerows(details)
            f.flush()
