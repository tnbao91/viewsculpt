import csv
import json
import time

import numpy as np
import planes73_metrics as sc
from planes73_cases import Mesh, flat
from sections75 import fresh, original, root
from transfer_review import samples

from viewsculpt.metrics import score

sc.root = root
dst = root / "release"


def collect():
    rows = []
    for t in fresh + original:
        p = root / t
        for _ in range(600):
            if (p / "revised-score.csv").exists():
                break
            time.sleep(1)
        info = json.loads((p / "revised.json").read_text())["sections"]
        same = (p / "standard.glb").read_bytes() == (p / "revised.glb").read_bytes()
        reference = flat(Mesh.load(p / "truth.glb"))
        for mode in ["standard", "revised"]:
            path = p / (mode + ".glb")
            m = Mesh.load(path)
            check = next(csv.DictReader((p / (mode + "-score.csv")).open()))
            assert (
                check["volume"] == "True"
                and int(check["tiny"]) == int(check["pairs"]) == 0
            )
            if mode == "revised" and same:
                rows.append(dict(rows[-1], mode=mode))
                continue
            if mode == "standard" and t in original:
                facets = list(
                    csv.DictReader(
                        (root.parent / "planes73" / t / "revised-facets.csv").open()
                    )
                )[5:]
            else:
                facets = sc.metrics(t, mode)[5:]
            assert len(facets) == 12
            values = {
                key: np.mean([float(r[key]) for r in facets])
                for key in ["iou", "depth_mae", "normal_deg"]
            }
            smooth = None
            if not same or t in ["Teeth", "Short"]:
                smooth = np.mean(
                    [
                        score(a, b)["normal_deg"]
                        for (_, a), (_, b) in list(zip(samples(reference), samples(m)))[
                            5:
                        ]
                    ]
                )
            rows.append(
                dict(
                    tag=t,
                    mode=mode,
                    changed=not same,
                    selected=mode == "revised" and info["selected"],
                    **values,
                    export_deg=smooth,
                    faces=len(m.faces),
                    parts=check["parts"],
                    euler=check["euler"],
                )
            )
        print(
            t,
            info.get("reason", "accepted"),
            same,
            [(r["depth_mae"], r["export_deg"]) for r in rows[-2:]],
            flush=True,
        )
        sc.save(dst / "partial.csv", rows)
    sc.save(dst / "summary.csv", rows)
    for part in [rows[:16], rows[16:], rows]:
        print(
            len(part) // 2,
            np.mean(
                np.array(
                    [[r[k] for k in ["depth_mae", "normal_deg", "iou"]] for r in part]
                ).reshape(-1, 2, 3),
                0,
            ),
        )
    for t in ["Teeth", "Short"]:
        for mode in ["truth", "standard", "revised"]:
            m = Mesh.load(root / t / (mode + ".glb"))
            print(
                t,
                mode,
                m.render("front", 192)[0][86, 96] + m.render("back", 192)[0][86, 95],
            )


if __name__ == "__main__":
    collect()
