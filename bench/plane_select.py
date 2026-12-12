"""Compare paths using the same camera views and independent fitted lighting."""

from dataclasses import replace

import numpy as np
from body_build import verify
from lamp import lights, policy
from plane_cut import propose
from warp_build import masks, supported

from viewsculpt import Mesh


def eligible(m, v):
    lighting = lights(m, v)
    return any(
        p["width"] * p["height"] >= 350 and p["bevel"] >= 3 and abs(p["slope"]) < 0.08
        for a in v
        for p in propose(m, a, lighting)
    )


def compare(a, b, v):
    # The sampling split isolates lighting estimation, not the preceding geometry fit.
    y, x = np.indices(v[0].mask.shape)
    parts = (x // 12 + 2 * (y // 12)) % 4

    def measure(obj):
        total = np.zeros(len(v))
        for i in range(4):
            train = [replace(view, mask=view.mask & (parts != i)) for view in v]
            light = lights(obj, train)
            for j, view in enumerate(v):
                from scipy import ndimage as nd

                z, n = obj.render(view.name, len(view.mask))
                pred = np.maximum(*[n @ g[:3] + g[3] for g in light[view.name]])
                valid = np.isfinite(z)
                err = np.where(
                    valid ^ view.mask,
                    50,
                    np.where(
                        valid & nd.binary_erosion(view.mask),
                        np.minimum(60, abs(pred - view.rgb.mean(2))),
                        0,
                    ),
                )
                total[j] += err[parts == i].sum()
        return total

    first, second = measure(a), measure(b)
    before, after = masks(a, v), masks(b, v)
    ok = (
        supported(first - second, before, after)
        and second.sum() < 0.95 * first.sum()
        and sum(r["iou"] for r in after) >= sum(r["iou"] for r in before)
    )
    return dict(original=first.tolist(), alternative=second.tolist(), selected=bool(ok))


def alternative(
    path,
    views,
    images,
    output,
    record,
    expected,
    run,
    feet,
    relief,
    ridges,
    warp,
    cavity,
):
    m = Mesh.load(path)
    if not eligible(m, views):
        return None
    try:
        with policy(False):
            other = run(
                images["front"].parent,
                output / "cpu-fit",
                True,
                feet,
                "lighting" in record,
                relief,
                ridges,
                warp,
                cavity,
                True,
            )
        b = Mesh.load(other)
        verify(b, expected)
        decision = compare(m, b, views)
        record["cpu_comparison"] = decision
        return other if decision["selected"] else None
    except ValueError as e:
        record["cpu_comparison"] = dict(selected=False, reason=str(e)[:180])
        return None


if __name__ == "__main__":
    from plane_probe import dest, names, prepare

    for k in ["deep", "shallow"]:
        v = prepare({a: dest / k / (a + ".png") for a in names}, 192, aligned=True)
        a, b = [
            Mesh.load(dest / k / path / "candidate.glb") for path in ["auto", "retry"]
        ]
        print(k, eligible(a, v), compare(a, b, v))
