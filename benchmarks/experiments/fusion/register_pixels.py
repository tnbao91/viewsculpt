"""Verify pixels independently of the shift report, plus subpixel translation probes."""

import csv
from collections import Counter

import numpy as np
from PIL import Image
from register_cases import offset, root, tags
from register_stress import variants

from viewsculpt import prepare, register_views
from viewsculpt.images import ROT


def check():
    rng = np.random.default_rng(1342)
    count = 0
    fractions = []
    for tag in tags:
        data = dict(np.load(root / f"{tag}.npz"))
        orig = {v.name: v for v in prepare(data, 192, aligned=True)}
        for label, test, delta in variants(data, rng):
            if delta is None:
                continue
            n = len(test["front"])
            clean = (
                orig
                if n == 192
                else {
                    v.name: v
                    for v in prepare(
                        {
                            k: np.asarray(Image.fromarray(a).resize((n, n)))
                            for k, a in data.items()
                        },
                        n,
                        aligned=True,
                    )
                }
            )
            moved, info = register_views(prepare(test, n, aligned=True))
            assert not register_views(moved)[1]["applied"], (tag, label)
            for v in moved:
                dy, dx = np.array(info["shifts_yx"][v.name]) + delta.get(v.name, (0, 0))
                source = clean[v.name]
                expected = offset(source.mask, dy, dx)
                assert (
                    np.array_equal(v.mask, expected)
                    and expected.sum() == source.mask.sum()
                )
                assert np.array_equal(
                    v.rgb[v.mask], offset(source.rgb, dy, dx)[expected]
                )
            count += 1
        for k, a in data.items():
            for f in [0.25, 0.5, 0.75]:
                shifted = Image.fromarray(a).transform(
                    (192, 192),
                    Image.Transform.AFFINE,
                    (1, 0, -2 - f, 0, 1, 1 + f),
                    resample=Image.Resampling.BILINEAR,
                )
                try:
                    moved, info = register_views(
                        prepare({**data, k: np.asarray(shifted)}, 192, aligned=True)
                    )
                except ValueError as e:
                    fractions.append([tag, k, f, "rejected", str(e), ""])
                    continue
                axes = [[] for _ in range(3)]
                for v in moved:
                    dy, dx = np.array(info["shifts_yx"][v.name]) + (
                        [-1 - f, 2 + f] if k == v.name else np.zeros(2)
                    )
                    for dr, d in zip(ROT[v.name][:2], [dx, -dy], strict=True):
                        axes[abs(dr).argmax()].append(d * dr.sum())
                fractions.append(
                    [tag, k, f, "accepted", "", max(np.ptp(axis) for axis in axes)]
                )
    print(count, "pixel and repeat checks")
    with (root / "release/fractional.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["tag", "camera", "fraction", "status", "reason", "max_axis_spread_px"]
        )
        writer.writerows(fractions)
    print(Counter((r[2], r[3], r[-1]) for r in fractions))


if __name__ == "__main__":
    check()
