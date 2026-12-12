"""Each cell lists observed scores and withheld-view scores separately."""

import csv
import json
import sys
from pathlib import Path

d = Path("audit/general57")
for t in sorted(d.glob("*/")):
    print(t.name, end="  ")
    for k in sys.argv[1:] or ["standard", "support", "cover"]:
        if not (t / f"{k}-score.csv").exists():
            continue
        a = next(csv.DictReader((t / f"{k}-score.csv").open()))
        h = json.loads((t / f"{k}.json").read_text())["trace"]
        print(
            "%s %d/%s/%s %.3f %.3f | %.0f %.2f %.2f"
            % (
                k[0],
                int(a["parts"]),
                a["euler"],
                a["pairs"],
                min(x["cost"] for x in h),
                float(a["input_iou"]),
                float(a["novel_xor"]),
                float(a["novel_depth_mae"]),
                float(a["novel_normal_deg"]),
            ),
            end="   ",
        )
    print()
