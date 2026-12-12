import json
import time

import planes73_metrics as score
from light74_blind import holdout
from light74_cases import Mesh, cases, group, np, root
from light74_fresh import fresh

score.root = root
tags = group + list(holdout) + list(fresh)
dst = root / "release"


def settings(t):
    if t in holdout:
        return holdout[t][:3]
    if t in fresh:
        return fresh[t][:3]
    return cases[t.removesuffix("RGB")], (0.4, -0.25), t.endswith("RGB")


def face(t, m):
    from viewsculpt.images import ROT

    return Mesh(m.vertices @ ROT[settings(t)[0]].T, m.faces)


def collect():
    summary = []
    for t in tags:
        p = root / t
        for _ in range(300):
            if (p / "revised-score.csv").exists():
                break
            time.sleep(1)
        k, s, enc = settings(t)
        ref = Mesh.load(p / "truth.glb").render(k, 192)[0]
        zmax = ref.max()
        inside = np.isfinite(ref) & (ref < zmax - 1.0)
        info = json.loads((p / "revised.json").read_text())["shadow"]
        for mode in ["standard", "revised"]:
            q = p / (mode + "-facets.csv")
            if (
                not q.exists()
                or q.stat().st_mtime < (p / (mode + ".glb")).stat().st_mtime
            ):
                rows = score.metrics(t, mode)
                score.save(q, rows)
            else:
                rows = list(score.csv.DictReader(q.open()))
            rows = rows[5:]
            obj = Mesh.load(p / (mode + ".glb"))
            z = obj.render(k, 192)[0]
            valid = inside & np.isfinite(z)
            summary.append(
                dict(
                    tag=t,
                    mode=mode,
                    view=k,
                    input="RGB" if enc else "pair",
                    selected=mode == "revised" and info["selected"],
                    depth=info.get("depth") if mode == "revised" else None,
                    truth_depth=zmax - ref[inside].min() if inside.any() else 0,
                    floor_mae=np.mean(abs(ref[valid] - z[valid]))
                    if valid.any()
                    else None,
                    missing=int((inside & ~valid).sum()),
                    **{
                        key: np.mean([float(r[key]) for r in rows])
                        for key in ("xor", "iou", "depth_mae", "normal_deg")
                    },
                )
            )
        print(
            t,
            info.get("reason", "ok"),
            [
                [round(r[x] or 0, 3) for x in ("depth_mae", "normal_deg", "floor_mae")]
                for r in summary[-2:]
            ],
            flush=True,
        )
    score.save(dst / "summary.csv", summary)
    for sub in (summary[:26], summary[26:38], summary[38:], summary[:38], summary):
        print(
            "n",
            len(sub) // 2,
            "selected",
            sum(r["selected"] for r in sub),
            np.round(
                np.array(
                    [
                        [r[x] for x in ("depth_mae", "normal_deg", "iou", "floor_mae")]
                        for r in sub
                        if r["floor_mae"] is not None
                    ]
                )
                .reshape(-1, 2, 4)
                .mean(0),
                4,
            ),
        )
        print(
            "all",
            np.round(
                np.array(
                    [[r[x] for x in ("depth_mae", "normal_deg", "iou")] for r in sub]
                )
                .reshape(-1, 2, 3)
                .mean(0),
                4,
            ),
        )


if __name__ == "__main__":
    collect()
