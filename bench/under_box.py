"""Recover total height from the outer projected edges of a bevelled foot."""

import numpy as np
from body_mirror import spans
from scipy.optimize import least_squares


def calibrate_box(p, views):
    mask = next(v.mask for v in views if v.name == "front")
    a = p["a"]
    floor = 95.5 + p["floor"]
    samples = []
    for y in range(int(floor), int(floor - 42), -1):
        if y < 0:
            break
        bands = spans(mask[y])
        if len(bands) != 2:
            break
        if abs(bands.mean(1) - 0.5 - p["x"]).max() > 1.5:
            break
        width = np.diff(bands).mean() / 2
        samples.append((y, width))
        if width < a - 2.2 and len(samples) > p["height"] * 2:
            break
    if len(samples) < 8 or samples[-1][1] > a - 1.4:
        return None
    rows, width = np.array(samples).T

    def cost(q):
        h, r = q
        vertical = np.maximum(0, abs(rows - floor + h) - h + r)
        return np.r_[np.hypot(width - a + r, vertical) - r, (r - p["height"]) * 0.5]

    x0 = [len(samples) / 2, p["height"]]
    q = least_squares(cost, x0, bounds=([3, 1], [26, a - 0.2])).x
    if q[0] <= q[1] or np.mean(abs(cost(q))) > 0.55:
        return None
    return dict(p, half=float(q[0]), height=float(q[1]))


if __name__ == "__main__":
    import json

    from fusion_report import summarize
    from inverse import calibrate
    from lod_repair import validate
    from under_eval import bottom, dest, inputs, truth
    from under_select import stats
    from under_solid import insert, warp

    from audit import plot

    m, v = inputs("robot")
    p = calibrate_box(
        json.loads((dest / "fits.json").read_text())["robot"]["profile"], v
    )
    print(p, flush=True)
    light = calibrate(m, v, True)[0][-2:]
    gt = truth("robot")
    models = {"target": gt, "prior": m}
    for key, fn, kw in [
        ("snap", warp, dict(lift=0.52)),
        ("full", insert, dict(shrink=1)),
        ("cut", insert, dict(cut=1.3)),
        ("total", insert, dict(cut=1.7)),
    ]:
        q = fn(m, p, v, **kw)
        validate(q, 0)
        models[key] = q
        q.save(dest / ("robot-box-" + key + ".glb"))
        r = stats(q, v, light)
        g = summarize(q, gt)
        b = bottom(q, gt)
        print(
            key,
            round(sum(r["loss"])),
            *[
                round(float(x), 4)
                for x in [
                    g["iou"],
                    g["depth_mae"],
                    g["normal_deg"],
                    b["base_z"],
                    b["base_angle"],
                ]
            ],
            flush=True,
        )
    plot("underside/box.png", models, ["front", 37, 125, "bottom"])
