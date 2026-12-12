"""Evaluate the inverse against exact pixel-center occlusion in a rectangular well."""

from planes73_shadow import infer, np, root, save

rows = []
for h in [0, 0.75, 1.8, 3.5, 5, 9, 12.8, 23, 44, 61, 93, 125]:
    for sx, sy in [(0.41, -0.23), (-0.33, 0.5), (0.73, 0.16), (-0.18, -0.14)]:
        y, x = np.indices((192, 192))
        inside = (x >= 41) & (x < 111) & (y >= 60) & (y < 132)
        u, v = x + 0.5 + sx * h, y + 0.5 + sy * h
        shadow = inside & ((u < 41) | (u >= 111) | (v < 60) | (v >= 132))
        a = np.where(shadow, 38, 178)
        b = infer(a, np.array([sx, sy]))
        if b:
            lo, hi = b[-2:]
            assert lo - 1e-8 <= h <= hi + 1e-8
            err = abs((lo + hi) / 2 - h)
        else:
            lo = hi = err = None
        rows.append(dict(depth=h, sx=sx, sy=sy, lo=lo, hi=hi, error=err))
save(root / "release/shadow-stress.csv", rows)
e = [r["error"] for r in rows if r["error"] is not None]
print(len(e), len(rows), np.mean(e), max(e))
