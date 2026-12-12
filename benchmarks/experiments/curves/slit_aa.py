import numpy as np
from scipy import ndimage as nd
from slit_sign import Mesh, prepare, root

from viewsculpt.sweep import illumination


def residual(m, vs, aa):
    n = len(vs[0].mask)
    _, _, (lit, dark) = illumination(m, vs)
    counts = []
    for v in vs:
        z, p = m.render(v.name, n * aa)
        mask = nd.binary_erosion(v.mask)
        pred = np.maximum(p @ lit[:3] + lit[3], p @ dark[:3] + dark[3])
        a = np.isfinite(z)

        def pool(x):
            return x.reshape(n, aa, n, aa).sum((1, 3))

        pred = pool(a * pred) / np.maximum(1, pool(a))
        err = abs(pred - v.rgb.mean(2))
        regions = nd.label(
            mask & (pool(a) > 0) & (err > 28), structure=np.ones((3, 3))
        )[0]
        counts.append(int(np.bincount(regions.ravel())[1:].max(initial=0)))
    return counts


if __name__ == "__main__":
    for f in sorted((root / "probe").glob("fit-*.glb")):
        vs = prepare(
            dict(np.load(f.with_name(f.name[4:]).with_suffix(".npz"))),
            192,
            aligned=True,
        )
        m = Mesh.load(f)
        print(f.stem, residual(m, vs, 1), residual(m, vs, 2), flush=True)
