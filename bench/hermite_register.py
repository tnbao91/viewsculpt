"""Probe alignment by voting on orthographic bounds across all five views."""

import csv

import numpy as np
from arch_fixture import model, pics
from freeform import reference
from hermite_cases import fixture, out

# Each physical axis is observable in at least three frames.
AXES = [
    [("front", 1, 1), ("back", 1, -1), ("top", 1, 1)],
    [("left", 1, 1), ("right", 1, -1), ("top", 0, 1)],
    [(k, 0, 1) for k in ("front", "back", "left", "right")],
]


def estimate(masks):
    shifts = {k: [0, 0] for k in masks}
    for group in AXES:
        limits = []
        for k, axis, sign in group:
            rows = np.flatnonzero(masks[k].any(axis=1 - axis)[::sign])
            limits.append([rows.min(), rows.max()])
        delta = np.median(limits, axis=0) - limits
        for (name, axis, sign), (a, b) in zip(group, delta, strict=True):
            if a == b and int(a) == a and abs(a) <= 5:
                shifts[name][axis] = sign * int(a)
    return shifts


if __name__ == "__main__":
    with (out / "release/registration.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "input",
                "dy",
                "dx",
                "predicted_correction",
                "exact",
                "foreground_xor",
            ]
        )
        for t in [
            "spot",
            "round",
            "pig",
            "flat",
            "lean",
            "tortoise",
            "beam",
            "beast",
            "stanford-bunny",
        ]:
            ref = (
                reference(t)
                if t in ["spot", "beast", "stanford-bunny"]
                else (fixture(t) if t in ["pig", "flat", "lean"] else model(t))
            )
            masks = {k: np.asarray(im)[:, :, 3] > 127 for k, im in pics(ref).items()}
            vals = []
            for name, dy, dx in [("none", 0, 0)] + [
                (k, y, x)
                for k in masks
                for y, x in [(0, 2), (2, 0), (-1, 0), (0, -1), (-3, 2)]
            ]:
                moved = masks.copy()
                if name != "none":
                    moved[name] = np.roll(masks[name], (dy, dx), (0, 1))
                shift = estimate(moved)
                errors = sum(
                    int(
                        np.count_nonzero(masks[k] ^ np.roll(moved[k], shift[k], (0, 1)))
                    )
                    for k in masks
                )
                vals.append(errors)
                w.writerow([t, name, dy, dx, str(shift), errors == 0, errors])
            print(t, vals[0], vals[1:].count(0), max(vals), flush=True)
