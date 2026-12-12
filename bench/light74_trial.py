import sys

from light74_cases import Image, Mesh, c, cases, group, np, root, slope
from planes73_trial import measure

from viewsculpt.shadow import carve, errors, fit


def trial(t):
    d = root / t
    vs = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
    q = next(v for v in vs if v.name == cases[t.removesuffix("RGB")])
    if t.endswith("RGB"):
        a, b = q.rgb[:, :, 0], q.rgb[:, :, 2]
    else:
        a, b = q.rgb.mean(2), np.array(Image.open(d / "second.png"))[:, :, :3].mean(2)
    opening, info = fit(a, b, q.mask, slope)
    print(t, info, flush=True)
    m = Mesh.load(d / "standard.glb")
    cand, face = carve(m, q, opening, info["depth"])
    ref = Mesh.load(d / "truth.glb")
    print(
        t,
        face,
        [int((x & ~y).sum()) for x, y in zip(errors(cand, vs), errors(m, vs))],
        measure(ref, cand).round(3),
        flush=True,
    )
    cand.save(d / "trial.glb")


if __name__ == "__main__":
    for t in sys.argv[1:] or group:
        try:
            trial(t)
        except ValueError as exc:
            print(t, exc, flush=True)
