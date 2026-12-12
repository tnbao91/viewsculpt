"""Experiment only. Match opposite antialiased silhouettes by first moments."""

import csv
from collections import Counter

import numpy as np
from PIL import Image
from scipy.ndimage import center_of_mass
from subpixel_stress import dest, independent, variants

from viewsculpt import prepare, prepare_registered
from viewsculpt.registration import _AXES


def dispersion(data, ignore):
    loss = 0
    for group in _AXES.values():
        centers = []
        for name, dim, sign in group:
            if name not in data or name == ignore:
                continue
            profile = data[name][..., 3].max(axis=1 - dim)[::sign] / 255
            indices = np.flatnonzero(profile > 0.05)
            lo, h = indices[0], indices[-1]
            centers.append((lo + h - profile[lo] + profile[h]) / 2)
        loss += np.ptp(centers)
    return loss


def pair(data):
    candidates = []
    for left, right in [("front", "back"), ("left", "right")]:
        diff = np.array(center_of_mass(data[left][..., 3])) - center_of_mass(
            data[right][:, ::-1, 3]
        )
        if np.max(abs(diff)) > 0.06:
            candidates.append((left, right, diff))
    if len(candidates) != 1:
        return data, None, None
    first, second, d = candidates[0]
    losses = [dispersion(data, k) for k in (first, second)]
    if abs(losses[0] - losses[1]) < 0.15:
        return data, None, None
    k, ref, correction = (
        (first, second, -d) if losses[0] < losses[1] else (second, first, d * [1, -1])
    )
    if np.max(abs(correction)) > len(data[k]) // 8:
        return data, None, None
    src = data[k]
    if src[[0, -1], :, 3].any() or src[:, [0, -1], 3].any():
        return data, None, None
    warped = independent(src, *correction)
    target = data[ref][:, ::-1, 3]
    a, b = warped[..., 3] / 255, target / 255
    if np.max(abs(a - b)) > 0.53 or np.sum(abs(a - b)) / b.sum() > 0.027:
        return data, None, None
    # Borrow coverage only inside the uncertainty band.
    ambiguous = (a > 0.15) & (a < 0.85)
    warped[ambiguous, 3] = target[ambiguous]
    return {**data, k: warped}, k, correction


def run():
    rows = []
    for tag, k, typ, data, shifted, dy, dx in variants():
        if typ not in ["render", "soft-clean", "soft-shift"]:
            continue
        trials = [(typ, shifted)]
        if typ == "soft-clean":
            im = Image.fromarray(data[k])
            trials.extend(
                [
                    (
                        "rotated",
                        np.asarray(im.rotate(10, resample=Image.Resampling.BILINEAR)),
                    ),
                    (
                        "scaled",
                        np.asarray(im.resize((204, 204)).crop((6, 6, 198, 198))),
                    ),
                ]
            )
        for scenario, img in trials:
            inp = {**data, k: img}
            fixed, chosen, correction = pair(inp)
            row = dict(
                tag=tag,
                scenario=scenario,
                camera=k,
                chosen=chosen or "-",
                max_error="",
                mismatch="",
                status="rejected",
            )
            rows.append(row)
            if chosen:
                row["max_error"] = (
                    max(abs(correction + [dy, dx])) if chosen == k else -1
                )
            try:
                views, info = prepare_registered(fixed, 192)
            except ValueError:
                continue
            row["status"] = "accepted"
            original = prepare(data, 192, aligned=True)
            row["mismatch"] = sum(
                (a.mask ^ b.mask).sum() for a, b in zip(views, original, strict=True)
            )
    with (dest / "opposite.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(Counter((r["scenario"], r["status"], r["chosen"] != "-") for r in rows))
    for r in rows:
        if r["scenario"] == "render":
            print(*r.values())


if __name__ == "__main__":
    run()
