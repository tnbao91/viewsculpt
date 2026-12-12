"""Propose a compact highlight only where current layered surfaces leave a residual."""

import numpy as np
from relief_polish import draw, geom, optimize, project
from scipy import ndimage as nd


def extra(head, parts, views, light):
    y, x = np.indices((192, 192))
    v = views[0]
    z = np.full_like(x, -200.0, dtype=float)
    pred = np.zeros_like(z)
    for p in [head, *parts]:
        t, d, g = draw(x, y, *project(*geom(p), v.R, 192), light[v.name])
        use = (t > 0) & (d > z)
        z[use] = d[use]
        pred[use] = g[use]
    diff = abs(v.rgb.mean(2) - pred)
    base = head[2] + head[5]
    select = (z > base + 1) & (diff > 14) & v.mask
    labels, n = nd.label(nd.binary_closing(select), np.ones((3, 3)))
    for i in np.argsort(np.bincount(labels.ravel()))[::-1]:
        yy, xx = np.where(labels == i)
        if i == 0 or len(xx) < 14 or len(xx) > 85:
            continue
        a, b = np.ptp(xx) / 2 + 0.5, np.ptp(yy) / 2 + 0.5
        if min(a, b) < 2 or max(a, b) > 6 or len(xx) < 1.9 * a * b:
            continue
        q = np.array(
            [xx.mean(), yy.mean(), a, b, np.sqrt(a * b) * 0.82, 0, 0, np.max(z[yy, xx])]
        )
        for _ in range(3):
            q = optimize(q, [head, *parts], views, light)
        t, d, g = draw(xx, yy, *project(*geom(q), v.R, 192), light[v.name])
        err = np.where(
            (t > 0) & (d > z[yy, xx]), abs(v.rgb.mean(2)[yy, xx] - g), diff[yy, xx]
        )
        if err.mean() < diff[yy, xx].mean() * 0.42:
            return q
    return None


if __name__ == "__main__":
    import json

    from body_build import verify
    from edge_select import loss
    from relief_build import diagnose
    from relief_patch import compose
    from relief_probe import dest, inputs
    from relief_score import board, truth

    for mode in ["world", "drift"]:
        m, v, lighting = inputs("hare", mode, "candidate")
        data = json.loads(
            (dest / "verified" / mode / "hare/decision.json").read_text()
        )["attempts"][0]
        head = np.array(data["shell"])
        parts = list(np.array(data["parts"]))
        q = extra(head, parts, v, lighting)
        print(mode, q, flush=True)
        if q is not None:
            parts.append(q)
        out = compose(m, head, parts, [], margin=0.8, reach=0.6, clear=True)
        verify(out, None)
        print(
            loss(m, v, lighting) - loss(out, v, lighting),
            diagnose(out, v, lighting, head),
            flush=True,
        )
        from lamp import lights, policy
        from lamp_data import root

        from viewsculpt.metrics import score

        src = root / mode / "hare" / ("rotated" if mode == "world" else "auto")
        cfg = json.loads((src / "run.json").read_text())["lighting"]
        with policy(True, cfg.get("world_axis")):
            newlight = lights(out, v)
            print("recalibrated", loss(m, v, lighting) - loss(out, v, newlight))
        for obj in (m, out):
            print(
                "iou",
                [
                    (
                        k.name,
                        round(
                            score(
                                truth("hare").render(k.name, 192),
                                obj.render(k.name, 192),
                            )["iou"],
                            5,
                        ),
                    )
                    for k in v
                ],
            )
        for obj, model in [(m, lighting), (out, lighting), (out, newlight)]:
            rows = []
            for view in v:
                d, n = obj.render(view.name, 192)
                pred = np.maximum(*[n @ g[:3] + g[3] for g in model[view.name]])
                ok = nd.binary_erosion(view.mask, iterations=2) & np.isfinite(d)
                diff = np.where(ok, pred - view.rgb.mean(2), 0)
                hp = abs(diff - nd.gaussian_filter(diff, 1.6))
                rows.append([hp.sum(), (diff**2).sum(), np.sum(abs(diff) > 10)])
            print("high", np.round(rows).astype(int).T.tolist())
        from audit import plot

        plot(
            "relief/" + mode + "-all.png",
            {"old": m, "new": out},
            ["front", "left", "right", "back", "top"],
        )
        board(
            {"Target": truth("hare"), "Prior": m, "Extra": out},
            dest / (mode + "-extra.png"),
            (0, 12, 33),
        )
