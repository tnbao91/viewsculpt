import sys

import numpy as np
from filter_trial import review
from research_geometry import reconstruct
from scipy import ndimage as nd
from topo_probe import Mesh, dest, field, inputs, marching_cubes, root
from topo_try import stats
from transfer_review import samples

from viewsculpt import support
from viewsculpt.volume import lifted


def restore(a, views, radius, blur):
    hull = np.ones(a.shape, bool)
    for v in views:
        hull &= lifted(v.mask, v.R)
    gain = np.zeros_like(a)
    for i in range(3):
        rays = hull.any(i)
        peak = np.where(hull, a, -4).max(i)
        target = np.minimum(radius, nd.distance_transform_edt(rays) * 0.55)
        delta = np.where(rays, np.clip(target - peak, 0, 4), 0)
        delta = nd.gaussian_filter(delta, blur)
        np.maximum(gain, np.expand_dims(delta, i), out=gain)
    return np.where(hull, a + gain, a)


def run(tag, full):
    vs = inputs(tag)
    a = field(tag)
    refs = dict(samples(Mesh.load(root / tag / "reference.glb"))) if full else None
    if full:
        for k in ["final", "topo"]:
            p = root / tag / (k + ".glb")
            if p.exists():
                print(k, review(Mesh.load(p), refs))
    for r, b in [(0, 0), (0.7, 1), (1.5, 1), (2, 2), (2.5, 1.5), (3, 2.5)]:
        t = restore(a, vs, r, b) if r else a
        miss = [
            (lifted(v.mask, v.R).squeeze() & (t.max(abs(v.R[2]).argmax()) <= 0))
            .sum()
            .item()
            for v in vs
        ]
        print(tag, r, b, stats(t), miss, flush=True)
        if full and r and stats(t)[1] == 1:

            def construct(views, size, extra):
                pts, f, *_ = marching_cubes(t, 0, allow_degenerate=False)
                pts = pts.astype(float) - (size - 1) / 2
                x, y, z = pts[f.T]
                if (x * np.cross(y, z)).sum() < 0:
                    f = f[:, ::-1].copy()
                return pts, f.astype(np.int32)

            support.construct_support = construct
            res = reconstruct(vs, size=192, aligned=True, fusion="clay")
            m = Mesh.load(res.save(dest / f"{tag}-{r}.glb"))
            print(review(m, refs), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag, False)
