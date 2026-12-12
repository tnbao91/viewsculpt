"""Summarize case level and paired held-out view changes."""

import csv

import numpy as np
from evidence61_cases import root
from evidence61_panel import show

dst = root / "release"
rows = list(csv.DictReader((dst / "summary.csv").open()))
assert len(rows) == 54
changed = []
for r in rows:
    p = root / r["tag"]
    if (p / "standard.glb").read_bytes() != (p / "final.glb").read_bytes():
        changed.append(r)
assert [r for r in rows if r["paired"] == "True"] == changed
print("changed", len(changed), "of", len(rows))
for tag, group in [("prior", rows[:48]), ("fresh", rows[48:]), ("all", rows)] + [
    (r["tag"], [r]) for r in changed
]:
    print("|", tag, "|", len(group), "|", end="")
    for key in ["novel_depth_mae", "novel_xor", "novel_normal_deg"]:
        print(
            " → ".join(
                f"{np.mean([float(r[k + key]) for r in group]):.3f}"
                for k in ["old_", ""]
            ),
            "|",
            end="",
        )
    print()
for k in ("depth_mae", "xor", "normal_deg"):
    diffs = []
    for r in changed:
        vs = [
            [
                a
                for a in csv.DictReader((root / r["tag"] / (m + "-views.csv")).open())
                if a["group"] == "novel"
            ]
            for m in ["standard", "final"]
        ]
        assert len(vs[0]) == len(vs[1]) == 12
        for x, y in zip(*vs):
            assert x["view"] == y["view"]
            diffs.append((float(y[k]) - float(x[k]), r["tag"], y["view"]))
    print(k, sum(d < 0 for d, *_ in diffs), sum(d > 0 for d, *_ in diffs), max(diffs))
print("parts", [(r["tag"], r["parts"]) for r in rows if r["parts"] != "1"])
show([(r["tag"], -45) for r in changed], "release/changed.png", "final", 192)
