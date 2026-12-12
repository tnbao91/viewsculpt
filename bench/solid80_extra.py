from scipy import ndimage as nd
from solid80 import Mesh, fit, np, root, views
from solid80_cases import cases

from viewsculpt.round_profile import axis

for t in cases:
    vs = views(root / t)
    a, b, _, _, top = [v.mask for v in vs]
    start = np.nonzero(a)[0].min()
    w = a.sum(1).max()
    cut = np.nonzero((a.sum(1) < w * 0.35) & (np.arange(192) > start + 14))[0][0]
    try:
        s = axis(top)
    except ValueError as err:
        print(t, err)
        continue
    p, e = fit(*vs[:2], cut, s)
    mask = a.copy()
    mask[cut:] = 0
    core = nd.distance_transform_edt(mask) > p[6] + 3
    L = vs[0].rgb.max(2).astype(float)
    grad = np.hypot(*np.gradient(L))
    m = Mesh.load(root / t / "base.glb")
    print(
        t,
        round(np.rad2deg(np.arctan(s)), 2),
        np.round(np.rad2deg(p[7:]), 1),
        round(e, 2),
        np.round(p[3:7], 2),
        int((grad[core] > 5).sum()),
        np.std(L[core]).round(1),
    )
