"""Test whether five full RGBA views identify the ordering of six vertical posts."""

from itertools import combinations

import numpy as np
from limb_transfer import Mesh, verify
from skimage.measure import marching_cubes
from sweep_probe import names, photo

from audit import plot
from viewsculpt.metrics import score


def fixture(right):
    x, y, z = np.ogrid[-96:97, -96:97, -96:97]
    inside = (abs(x) <= 40) & (abs(z) <= 74) & (abs(y - 46) <= 8)
    for i, k in enumerate(range(-60, 61, 24)):
        side = i in right
        inside |= (
            (abs(x - (24 if side else -24)) <= 6)
            & (abs(z - k) <= 6)
            & (y >= -60)
            & (y <= 42)
        )
    v, f, *_ = marching_cubes(inside.astype("f"), 0.5, gradient_direction="ascent")
    return Mesh((v.astype(float) - 96) / 96, f.astype(int))


if __name__ == "__main__":
    a, b = fixture((1, 3, 5)), fixture((1, 2, 5))
    for m in (a, b):
        print(verify(m, 2))
    for k in [*names, 37, 65, 125, "bottom"]:
        p, q = [m.render(k, 192) for m in (a, b)]
        diff = np.any(np.asarray(photo(*p)) != np.asarray(photo(*q)), axis=-1)
        print(k, diff.sum(), score(p, q)["iou"])
        if k in names:
            assert not diff.any()
        else:
            assert diff.any()
    plot(
        "limbs/release/limit.png",
        {"A": a, "B": b},
        ["front", "left", "top", 65, "bottom"],
        False,
    )

    # Choose an extra view by the minimum separation of any two hypotheses.
    orders = list(combinations(range(6), 3))
    centers = np.array(
        [[24 if j in right else -24 for j in range(6)] for right in orders]
    )
    z = np.arange(-60, 61, 24)

    def separation(masks):
        i, j = np.triu_indices(len(masks), 1)
        distances = np.sum(masks[i] != masks[j], axis=1)
        return int(distances.min()), float(distances.mean())

    def predict(angle):
        u = np.deg2rad(angle)
        c = centers * np.cos(u) + z * np.sin(u)
        radius = 6.5 * (np.cos(u) + np.sin(u))
        return separation((abs(c[:, :, None] - np.arange(-95.5, 96)) < radius).any(1))

    best = max(range(1, 90), key=predict)
    print("Predicted", best, predict(best), flush=True)
    masks = {k: [] for k in [*names, best, 45, 65]}
    for order in orders:
        m = fixture(order)
        for k, values in masks.items():
            pair = m.render(k, 192)
            if k in names:
                pixels = np.asarray(photo(*pair))
                if values:
                    assert np.array_equal(values[0], pixels)
                else:
                    values.append(pixels)
            else:
                values.append(np.isfinite(pair[0]).ravel())
    for k, values in masks.items():
        if k not in names:
            print("Rendered", k, separation(np.array(values)), flush=True)
    print(len(orders), "identical RGBA sets")
