import csv
import json

import numpy as np
from edge49_review import save
from evidence61_cases import root as out
from evidence61_fresh import cases as fresh_cases
from evidence61_panel import show
from trace59_blind import tests
from trace59_run import tags as alltags
from trace60_unseen import cases

rows = []
changes = []
hold = ["blind-" + t for t in tests]
extra = ["test-" + t for t in cases]
fresh = ["fresh-" + t for t in fresh_cases]
for t in alltags + hold + extra + fresh:
    p = out / t
    scores = [
        next(csv.DictReader((p / f"{k}-score.csv").open()))
        for k in ["standard", "final"]
    ]
    a, b = scores
    assert b["volume"] == "True" and int(b["pairs"]) == int(b["tiny"]) == 0
    report = json.loads((p / "final.json").read_text())["multiview"]
    old = json.loads((p / "standard.json").read_text())["multiview"]
    assert all(x <= y for x, y in zip(report["mask_errors"], old["mask_errors"]))
    row = dict(
        tag=t,
        old_parts=a["parts"],
        parts=b["parts"],
        old_branch=old["selected"],
        branch=report["selected"],
        paired=report.get("contacts", {}).get("accepted", False),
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
for group in [
    rows[:39],
    rows[39:44],
    rows[44:48],
    rows[:48],
    rows[48:],
    rows[:44],
    rows,
]:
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
show([(t, -45) for t in extra], "release/unseen.png", "final", 192)

show([(t, -45) for t in fresh], "release/transfer.png", "final", 192)
show(
    [(t, -45) for t in extra],
    "release/compare.png",
    "final",
    228,
)
