import csv
import json
import time

import numpy as np
import planes73_metrics as sc
from match76 import Mesh, cases, root
from match76_extra import extra
from match76_fresh import fresh
from match76_unseen import unseen
from scipy.ndimage import label

sc.root = root
dst = root / "release"
rows = []
for t in list(cases) + list(fresh) + list(extra) + list(unseen):
    p = root / t
    for _ in range(180):
        if (p / "revised-score.csv").exists():
            break
        time.sleep(1)
    info = json.loads((p / "revised.json").read_text())["sections"]
    truth = Mesh.load(p / "truth.glb").render("top", 192)[0] >= 0
    same = (p / "standard.glb").read_bytes() == (p / "revised.glb").read_bytes()
    for mode in ["standard", "revised"]:
        m = Mesh.load(p / (mode + ".glb"))
        check = next(csv.DictReader((p / (mode + "-score.csv")).open()))
        if mode == "revised" and same:
            vals = {k: rows[-1][k] for k in ["iou", "depth_mae", "normal_deg"]}
        else:
            path = p / (mode + "-facets.csv")
            if (
                not path.exists()
                or path.stat().st_mtime < (p / (mode + ".glb")).stat().st_mtime
            ):
                sc.save(path, sc.metrics(t, mode))
            f = list(csv.DictReader(path.open()))[5:]
            vals = {
                k: np.mean([float(r[k]) for r in f])
                for k in ["iou", "depth_mae", "normal_deg"]
            }
        actual = m.render("top", 192)[0] >= 0
        rows.append(
            dict(
                tag=t,
                mode=mode,
                method=info.get("method", "fallback") if mode == "revised" else "",
                selected=mode == "revised" and info["selected"],
                changed=not same,
                **vals,
                top_iou=(actual & truth).sum() / (actual | truth).sum(),
                truth_parts=label(truth)[1],
                parts=label(actual)[1],
                extra=int((actual & ~truth).sum()),
                missing=int((truth & ~actual).sum()),
                pairs=check["pairs"],
                tiny=check["tiny"],
                volume=check["volume"],
                faces=len(m.faces),
            )
        )
    print(
        t,
        info.get("method", "fallback"),
        [
            [
                round(r[k], 3)
                for k in ["depth_mae", "top_iou", "parts", "extra", "missing"]
            ]
            for r in rows[-2:]
        ],
        flush=True,
    )
    sc.save(dst / "summary.csv", rows)
for part in [rows[:26], rows[26:40], rows[40:50], rows[50:], rows]:
    print(
        len(part) // 2,
        np.mean(
            np.array(
                [
                    [r[k] for k in ["depth_mae", "normal_deg", "iou", "top_iou"]]
                    for r in part
                ]
            ).reshape(-1, 2, 4),
            0,
        ),
    )
