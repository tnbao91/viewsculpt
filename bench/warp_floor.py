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
    for inset in [0.3, 0.35, 0.4, 0.45, 0.5]:
        for drop in [0.6, 0.7, 0.8, 0.9]:
            new = carve(m, dict(d, drop=drop, inset=inset))
            print(inset, drop, round((prior - loss(new, v, light))[-1]), flush=True)
