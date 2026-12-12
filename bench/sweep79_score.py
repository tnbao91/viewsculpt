import csv
import json
import time

import numpy as np
from link78_score import conflicts, samples, score, topology
from sweep79_cases import shapes, turns
from sweep79_check import Mesh, known, root, tags

from viewsculpt.mesh import rotation

dst = root / "release"
order = known[1:] + tags + known[:1]
angles = {
    **dict(zip(known, [0, 90, 0, 18])),
    **{k + "-base": v for k, v in turns.items()},
    **{k: v[-1] for k, v in shapes.items()},
}


def local(m, t):
    q = Mesh(m.vertices @ rotation(-angles[t]).T, m.faces)
    a = q.render("front", 192)[0]
    b = q.render("back", 192)[0][:, ::-1]
    return np.where(np.isfinite(a) & np.isfinite(b), a + b, np.nan)


def save(name, rows):
    with (dst / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(prefix=""):
    rows = []
    views = []
    for t in order:
        p = root / t
        ref = Mesh.load(p / "truth.glb")
        gt = list(samples(ref))[5:]
        thickness = local(ref, t)
        mask = np.isfinite(thickness)
        y0 = np.flatnonzero(mask.any(1))[0]
        width = mask[: y0 + 20].sum(1).max()
        end = y0 + 12 + np.flatnonzero(mask[y0 + 12 :].sum(1) < 0.45 * width)[0]
        y, x = np.indices(mask.shape)
        patch = (
            mask
            & (y > y0 + 0.2 * (end - y0))
            & (y < end - 0.2 * (end - y0))
            & (abs(x - 96) < 0.3 * width)
        )
        assert patch.sum() > 180
        for i in range(420):
            if (p / "ship.json").exists():
                break
            time.sleep(1)
        links = json.loads((p / "ship.json").read_text()).get("links", {})
        for k in ["before", "ship"]:
            m = Mesh.load(p / (k + ".glb"))
            parts, holes = topology(m.vertices, m.faces)
            assert not len(conflicts(m.vertices, m.faces)[0])
            trial = local(m, t)
            ok = patch & np.isfinite(trial)
            stats = []
            for i, ((key, a), (_, b)) in enumerate(zip(gt, list(samples(m))[5:])):
                s = score(a, b)
                stats.append([s["depth_mae"], s["iou"], s["normal_deg"]])
                views.append(
                    dict(
                        tag=t,
                        mode=k,
                        camera=key,
                        depth=s["depth_mae"],
                        iou=s["iou"],
                        normal=s["normal_deg"],
                    )
                )
            depth, iou, normal = np.mean(stats, axis=0)
            rows.append(
                dict(
                    tag=t,
                    mode=k,
                    method="both" if "feet" in links else links.get("method", "none"),
                    parts=parts,
                    holes=holes,
                    depth=depth,
                    iou=iou,
                    normal=normal,
                    truth=thickness[patch].mean(),
                    thickness=trial[ok].mean(),
                    error=abs(thickness[ok] - trial[ok]).mean(),
                    coverage=ok.sum() / patch.sum(),
                )
            )
        print(
            t,
            *[
                [
                    round(float(r[j]), 3)
                    for j in [
                        "depth",
                        "iou",
                        "normal",
                        "truth",
                        "thickness",
                        "error",
                        "coverage",
                    ]
                ]
                for r in rows[-2:]
            ],
            flush=True,
        )
        save(prefix + "summary.csv", rows)
        save(prefix + "angles.csv", views)


if __name__ == "__main__":
    import sys

    if "blind" in sys.argv:
        from sweep79_blind import fresh

        order = list(fresh)
        angles.update({k: v[-1] for k, v in fresh.items()})
        main("blind-")
    else:
        main()
