"""Measure actual cap separation and tilt using the known fixture cut plane."""

import csv

import numpy as np
from scipy.spatial.transform import Rotation
from slit_cases import Mesh, dest, root


def read(prefix):
    rows = []
    for path in sorted(root.glob(prefix + "-*.csv")):
        rows.extend(csv.DictReader(path.open()))
    return rows


def save(name, rows):
    with (dest / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    cases = read("check")
    widths = read("width")
    assert len(cases) == len({(r["kind"], r["angle"], r["aa"]) for r in cases}) == 71
    assert len(widths) == len({(r["shape"], r["width_px"]) for r in widths}) == 21
    save("cases.csv", cases)
    save("widths.csv", widths)
    rows = []
    for row in cases:
        if row["kind"] != "gap" or row["status"] != "correct":
            continue
        angle = int(row["angle"])
        suffix = "" if row["aa"] == "1" else "-hard"
        path = dest / f"cpu-gap-{angle}{suffix}.glb"
        obj = Mesh.load(path)
        assert len(obj.vertices) == 256 * 64 + 130
        rot = Rotation.from_euler("y", angle, degrees=True) * Rotation.from_euler(
            "xyz", [-39, 21, 53], degrees=True
        )
        v = rot.inv().apply(obj.vertices) * 96
        centers = v[-2:]
        assert np.all(abs(centers[:, 0] - 0.57 * 96) < 1)
        # Each capped end has a narrow rim and a triangle fan.
        # Read positions from the exported cross sections, independent of JSON.
        rims = v[: 256 * 64].reshape(256, 64, 3)[[0, -1]]
        order = np.argsort(centers[:, 1])
        y = centers[order, 1]
        edges = rims[order, :, 1]
        expected = 96 * 0.036
        lo, hi = edges
        rows.append(
            dict(
                angle=angle,
                aa=row["aa"],
                target_px=expected,
                center_width_px=y[1] - y[0],
                width_error_px=abs(y[1] - y[0] - expected),
                midpoint_error_px=abs(y.mean()),
                clearance_px=hi.min() - lo.max(),
                edge_error_p95_px=np.percentile(
                    np.abs(edges - np.array([[-1], [1]]) * expected / 2), 95
                ),
            )
        )
    save("ends.csv", rows)
    from collections import Counter

    print(Counter((r["kind"], r["status"]) for r in cases))
    print(Counter((r["shape"], r["status"]) for r in widths))
    print("min, median, max")
    for k in list(rows[0])[3:]:
        print(k, np.percentile([r[k] for r in rows], [0, 50, 100]))


if __name__ == "__main__":
    main()
