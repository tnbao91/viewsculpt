"""Compare equal geometry across two shading conventions and inspect interior Z."""

import numpy as np
from edge49_review import save
from fillet53_panel import meshes
from fillet53_run import dst, images
from PIL import Image
from transfer_review import names, samples

from viewsculpt.metrics import score


def local():
    rows = []
    y, x = np.indices((192, 192))
    for t in [
        "loft",
        "short",
        "tall",
        "angle-loft",
        "angle-short",
        "angle-tall",
        "tray",
        "shallow",
        "bin",
        "dock",
        "plate",
        "locker",
        "side",
    ]:
        key = "right" if t == "side" else "front"
        z, za, zb = [q.render(key, 192)[0] for q in meshes(t)]
        if t in ["tray", "shallow", "bin"]:
            a, b, c, d = 51, 147, 62, 136
        elif t in ["dock", "plate", "locker", "side"]:
            a, b, c, d = 52, 132, 48, 126
        else:
            a, b, c, d = 39, 147, 57, 121
        region = (x >= a + 6) & (x < b - 6) & (y >= c + 6) & (y < d - 6)
        floor = np.percentile(z[region], 5)
        for name, mask in [
            ("floor", region & (abs(z - floor) < 0.1)),
            ("raised", region & (z > floor + 1)),
            ("interior", region),
        ]:
            if not mask.any():
                continue
            assert np.isfinite(za[mask]).all() and np.isfinite(zb[mask]).all()
            rows.append(
                dict(
                    tag=t,
                    region=name,
                    count=int(mask.sum()),
                    before=abs(za[mask] - z[mask]).mean(),
                    after=abs(zb[mask] - z[mask]).mean(),
                )
            )
    save(dst / "regions.csv", rows)
    for r in rows:
        if r["region"] == "interior":
            print(r["tag"], round(r["before"], 3), round(r["after"], 3))
    for k, path in images("tray").items():
        np.testing.assert_array_equal(
            np.asarray(Image.open(path)), np.asarray(Image.open(images("shallow")[k]))
        )
    for a, b in zip(meshes("tray")[1:], meshes("shallow")[1:], strict=True):
        np.testing.assert_array_equal(a.vertices, b.vertices)
        np.testing.assert_array_equal(a.faces, b.faces)


def consistency():
    rows = []
    for t in ["loft", "short", "tall", "deck"]:
        a, b = meshes(t), meshes("angle-" + t)
        np.testing.assert_array_equal(a[0].vertices, b[0].vertices)
        np.testing.assert_array_equal(a[0].faces, b[0].faces)
        for stage, i in [("before", 1), ("after", 2)]:
            vals = [
                score(u, v)
                for (k, u), (j, v) in zip(samples(a[i]), samples(b[i]), strict=True)
                if k not in names and k == j
            ]
            assert len(vals) == 12
            rows.append(
                dict(
                    tag=t,
                    stage=stage,
                    **{
                        key: np.mean([v[key] for v in vals])
                        for key in ["depth_mae", "normal_deg", "iou"]
                    },
                )
            )
    save(dst / "consistency.csv", rows)
    print("paired", np.array([r["depth_mae"] for r in rows]).reshape(-1, 2).mean(0))


if __name__ == "__main__":
    local()
    consistency()
