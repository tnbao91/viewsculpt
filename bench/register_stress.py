"""Check unrelated input translations up to one world translation, plus malformed pairs."""

import csv
import json
from collections import Counter

import numpy as np
from PIL import Image
from register_cases import root, shifted, tags

from viewsculpt import prepare, register_views
from viewsculpt.images import ROT


def variants(data, rng):
    yield "clean", data, {}
    for k in data:
        for dy, dx in [(0, 2), (2, 0), (-1, 0), (0, -1), (-3, 2)]:
            delta = {k: (dy, dx)}
            yield "single", shifted(data, delta), delta
    for count in [2, 5]:
        for _ in range(15):
            delta = {
                str(k): list(map(int, rng.integers(-9, 10, size=2)))
                for k in rng.choice(list(data), size=count, replace=False)
            }
            yield f"multi{count}", shifted(data, delta), delta
    for k in data:
        for label, p in [("resize", 1.06), ("crop", 1.0), ("rotate", 1.0)]:
            im = Image.fromarray(data[k])
            if label == "resize":
                side = round(192 * p)
                new = np.asarray(im.resize((side, side)).crop((6, 6, 198, 198)))
            elif label == "crop":
                new = shifted(data, {k: (0, 96)})[k]
            else:
                new = np.asarray(im.rotate(10, resample=Image.Resampling.BILINEAR))
            yield label, {**data, k: new}, None
    for n in (128, 256):
        scaled = {
            k: np.asarray(Image.fromarray(a).resize((n, n))) for k, a in data.items()
        }
        delta = {"left": (2, 3)}
        yield f"resample{n}", shifted(scaled, delta), delta


def main():
    rng = np.random.default_rng(1342)
    totals = {}
    with (root / "release/stress.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "tag",
                "type",
                "injected_yx",
                "result",
                "predicted_yx",
                "world_offset_xyz",
                "reason",
            ]
        )
        for t in tags:
            data = dict(np.load(root / f"{t}.npz"))
            for label, test, delta in variants(data, rng):
                vs = prepare(test, len(test["front"]), aligned=True)
                pred = {}
                residual = {}
                reason = ""
                try:
                    moved, info = register_views(vs)
                    json.dumps(info, allow_nan=False)
                    pred = info["shifts_yx"]
                    if delta is None:
                        result = "accepted"
                    else:
                        errors = []
                        for v in moved:
                            dy, dx = np.array(pred[v.name]) + delta.get(v.name, (0, 0))
                            for dr, d in zip(ROT[v.name][:2], [dx, -dy], strict=True):
                                axis = "xyz"[abs(dr).argmax()]
                                value = int(d * dr.sum())
                                errors.append(residual.setdefault(axis, value) != value)
                        result = (
                            "misaligned"
                            if any(errors)
                            else "translated"
                            if any(residual.values())
                            else "exact"
                        )
                except ValueError as exc:
                    result = "rejected"
                    reason = str(exc)
                totals.setdefault(label, Counter())[result] += 1
                w.writerow([t, label, delta, result, pred, residual, reason])
    for k, v in totals.items():
        print(k, v)


if __name__ == "__main__":
    main()
