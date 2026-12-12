"""Additional independently rendered objects and two-camera counterexamples."""

import csv
from collections import Counter

import numpy as np
from subpixel_opposite import pair
from subpixel_stress import dest, names, prepare, prepare_registered, reference, render

rows = []
rng = np.random.default_rng(55118)
for tag in ["armadillo", "bimba", "horse", "nefertiti", "igea"]:
    m = reference(tag)
    base = {k: render(m, k) for k in names}
    original = prepare(base, 192, aligned=True)
    for cam in names:
        shift = rng.uniform(-6, 6, 2)
        inp = {**base, cam: render(m, cam, *shift)}
        for scenario in ["one", "two"]:
            if scenario == "two":
                if cam == "top":
                    continue
                other = {
                    "left": "right",
                    "right": "left",
                    "front": "back",
                    "back": "front",
                }[cam]
                inp[other] = render(m, other, *rng.uniform(-6, 6, 2))
            fixed, chosen, correction = pair(inp)
            for method, data in [("base", inp), ("pair", fixed), ("guard", fixed)]:
                row = dict(
                    tag=tag,
                    cam=cam,
                    scenario=scenario,
                    method=method,
                    status="rejected",
                    chosen=chosen if method != "base" else "",
                    error="",
                    mask_px="",
                    reason="",
                )
                rows.append(row)
                if method != "base" and chosen and scenario == "one":
                    row["error"] = max(abs(shift + correction)) if chosen == cam else -1
                try:
                    views, info = prepare_registered(data, 192)
                except ValueError as exc:
                    row["reason"] = str(exc)
                    continue
                if method == "guard" and chosen and info["applied"]:
                    row["chosen"] = ""
                    try:
                        views, info = prepare_registered(inp, 192)
                    except ValueError as exc:
                        row["reason"] = str(exc)
                        continue
                row["status"] = "accepted"
                row["mask_px"] = sum(
                    (a.mask ^ b.mask).sum()
                    for a, b in zip(original, views, strict=True)
                )
    print(
        tag,
        Counter(
            (r["scenario"], r["method"], r["status"]) for r in rows if r["tag"] == tag
        ),
        flush=True,
    )
with (dest / "holdout.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
