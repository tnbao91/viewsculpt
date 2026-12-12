import csv
import json
import sys
import time

import numpy as np
from planes73_blind import holdout
from planes73_cases import Mesh, flat, root, tags
from planes73_relief import tags as relief
from planes73_transfer import cases
from transfer_review import samples

from viewsculpt.metrics import score


def metrics(t, mode):
    d = root / t
    m = Mesh.load(d / (mode + ".glb"))
    ref = Mesh.load(d / "truth.glb")
    rows = []
    for (a, truth), (b, value) in zip(samples(flat(ref)), samples(flat(m))):
        assert a == b
        rows.append(
            dict(
                tag=t,
                mode=mode,
                view=str(a),
                xor=np.count_nonzero(np.isfinite(truth[0]) ^ np.isfinite(value[0])),
                **score(truth, value),
            )
        )
    return rows


def save(path, rows):
    with path.open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "final"
    summary = []
    for t in tags + relief + cases + holdout:
        p = root / t
        for _ in range(180):
            if all((p / (k + "-score.csv")).exists() for k in ("standard", mode)):
                break
            time.sleep(1)
        for k in ("standard", mode):
            q = p / (k + "-facets.csv")
            if not q.exists() or q.stat().st_mtime < max(
                (p / "truth.glb").stat().st_mtime, (p / (k + ".glb")).stat().st_mtime
            ):
                save(q, metrics(t, k))
            rows = list(csv.DictReader(q.open()))[5:]
            assert len(rows) == 12
            summary.append(
                dict(
                    tag=t,
                    mode=k,
                    **{
                        key: np.mean([float(row[key]) for row in rows])
                        for key in ("xor", "iou", "depth_mae", "normal_deg")
                    },
                )
            )
        info = (
            json.loads((p / (mode + ".json")).read_text())["multiview"]
            .get("planes", {})
            .get("faces", [])
        )
        print(
            t,
            [(i, v) for i, v, w in info],
            np.round(
                [
                    [r[k] for k in ("xor", "depth_mae", "normal_deg")]
                    for r in summary[-2:]
                ],
                4,
            ).tolist(),
            flush=True,
        )
    save(root / "release" / (mode + "-summary.csv"), summary)
    for s in (summary[:24], summary[24:40], summary[40:], summary):
        print(
            np.array(
                [
                    [row[k] for k in ("xor", "iou", "depth_mae", "normal_deg")]
                    for row in s
                ]
            )
            .reshape(-1, 2, 4)
            .mean(0)
        )
