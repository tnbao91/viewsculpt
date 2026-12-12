import csv

import numpy as np
from depth55 import root
from edge49_review import save

dst = root.parent / "gamma56"
folder = dst / "56102"
rows = [r for i in range(4) for r in csv.DictReader((folder / f"glb-{i}.csv").open())]
assert len(rows) == 240
save(dst / "glb.csv", sorted(rows, key=lambda r: int(r["id"])))


def accepted(method):
    return {
        int(r["id"]): r
        for r in rows
        if r["method"] == method and r["status"] == "accepted"
    }


old = accepted("linear")
new = accepted("auto")
common = sorted(old.keys() & new.keys())
if __name__ == "__main__":
    for group in (old, new):
        print(
            len(group),
            sum(v["count"] != v["detected"] for v in group.values()),
            np.mean([float(v["depth"]) for v in group.values()]),
            max((float(v["depth"]), k) for k, v in group.items()),
        )
    print("paired", len(common), "lost", old.keys() - new.keys())
    for metric in ("depth", "normal", "mask", "worst"):
        a = np.array(
            [[float(group[i][metric]) for group in (old, new)] for i in common]
        )
        print(metric, a.mean(0), sum(a[:, 0] > a[:, 1]), sum(a[:, 0] < a[:, 1]))
    print(
        "largest improvement",
        sorted([(float(old[i]["depth"]) - float(new[i]["depth"]), i) for i in common])[
            -4:
        ],
    )
    print(
        "two",
        [
            (i, round(float(new[i]["depth"]), 3))
            for i in common
            if new[i]["count"] == "2"
        ],
    )
    print(
        "miss",
        [
            (r["id"], r["status"])
            for r in rows
            if r["method"] == "auto" and r["count"] != "0" and r["status"] != "accepted"
        ],
    )
