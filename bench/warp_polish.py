import numpy as np
from body_build import verify
from inverse import optimize
from warp_carve import Mesh, carve, estimate, lights, loss
from warp_objects import names, root

from viewsculpt import prepare

if __name__ == "__main__":
    base = root / "mug"
    v = prepare({k: base / (k + ".png") for k in names}, 192, aligned=True)
    m = Mesh.load(base / "build/candidate.glb")
    d = estimate(m, v)
    light = lights(m, v)
    prior = loss(m, v, light)
    for drop, inset in [(0.8, 0.35), (0.75, 0.375), (0.75, 0.4)]:
        new = carve(m, dict(d, drop=drop, inset=inset))
        print(
            "initial", inset, drop, round((prior - loss(new, v, light))[-1]), flush=True
        )
        x, y, z = new.vertices.T * 96
        fixed = (
            (np.hypot(x - d["x"], z - d["z"]) < d["inner"] + 0.1)
            & (y >= d["floor"] - 0.1)
            & (y < d["floor"] + d["wall"])
        )
        for rate in [0.02, 0.006]:
            after = optimize(
                new,
                v,
                steps=16,
                rate=rate,
                tether=0,
                pooled=True,
                mobility=fixed,
                grazing=True,
                radius=1,
            )
            try:
                verify(after, 0)
            except ValueError:
                continue
            print(rate, round((prior - loss(after, v, light))[-1]), flush=True)
