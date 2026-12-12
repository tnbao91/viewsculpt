import csv
import json

import general57_maps as maps
import numpy as np
from edge49_review import save
from limb58_holdout import tests
from limb58_panel import show
from limb58_run import alltags, out

rows = []
changes = []
hold = ["new-" + t for t in tests]
for t in alltags + hold:
    p = out / t
    scores = [
        next(csv.DictReader((p / f"{k}-score.csv").open()))
        for k in ["standard", "final"]
    ]
    a, b = scores
    assert b["volume"] == "True" and int(b["pairs"]) == int(b["tiny"]) == 0
    report = json.loads((p / "final.json").read_text())["multiview"]
    old = json.loads(
        (
            (p / "standard.json")
            if t in hold
            else (p / "../../general57" / t / "final.json")
        ).read_text()
    )["multiview"]
    row = dict(
        tag=t,
        old_parts=a["parts"],
        parts=b["parts"],
        old_branch=old["selected"],
        branch=report["selected"],
        trim=report.get("branches", {}).get("accepted", False),
        input_mask_old=sum(old["mask_errors"]),
        input_mask_new=sum(report["mask_errors"]),
    )
    for key in [
        "novel_xor",
        "novel_depth_mae",
        "novel_normal_deg",
        "novel_iou",
        "input_depth_mae",
    ]:
        row["old_" + key] = float(a[key])
        row[key] = float(b[key])
    rows.append(row)
    if a["novel_depth_mae"] == b["novel_depth_mae"]:
        continue
    changes.append(t)
    print(t, list(row.values())[7:])
    vs = [
        [
            r
            for r in csv.DictReader((p / f"{k}-views.csv").open())
            if r["group"] == "novel"
        ]
        for k in ["standard", "final"]
    ]
    for key in ["xor", "depth_mae", "normal_deg"]:
        d = np.array([float(y[key]) - float(x[key]) for x, y in zip(*vs)])
        print(key, (d < 0).sum(), (d > 0).sum(), d.max())
save(out / "release/summary.csv", rows)
print("changed", changes)
for group in [rows[:31], rows[31:], rows]:
    print(
        len(group),
        [
            np.mean([r[k] for r in group])
            for k in [
                "old_novel_depth_mae",
                "novel_depth_mae",
                "old_novel_xor",
                "novel_xor",
            ]
        ],
    )
maps.root = out
maps.masks(changes, "masks.png")
show([(t, -45) for t in hold], "release/transfer.png", "final", 192)
show([(t, -45) for t in changes], "release/compare.png", "final", 228)
