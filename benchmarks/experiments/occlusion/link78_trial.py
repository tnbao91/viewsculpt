from link78 import Mesh, nd, np, old, root, source, tm, views
from skimage.measure import marching_cubes
from transfer_review import samples

from viewsculpt.contour import errors
from viewsculpt.metrics import score
from viewsculpt.multiview import topology
from viewsculpt.surface import conflicts


def evaluate(t, m, vs):
    print(
        t,
        len(m.faces),
        topology(m.vertices, m.faces),
        conflicts(m.vertices, m.faces)[1],
        [int(a.sum()) for a in errors(m, vs)],
        flush=True,
    )
    truth = Mesh.load(source / t / "truth.glb")
    vals = []
    for (k, a), (_, b) in zip(samples(truth), samples(m)):
        s = score(a, b)
        vals.append([s[i] for i in ["depth_mae", "normal_deg", "iou"]])
    print(
        "inputs",
        np.round(vals[:5], 3),
        "novel",
        np.round(np.mean(vals[5:], 0), 4),
        flush=True,
    )


def panel(m, vs, method):
    a, b, _, _, top = vs
    n = len(top.mask)
    cut = 75
    x = np.arange(n)
    zmin = top.mask.argmax(0)
    bright = top.rgb.max(2).astype(float)
    grad = nd.gaussian_filter(bright, 1, order=(1, 0))
    edges = np.argmax(grad[55:76], 0) + 55
    good = (
        (edges >= 65)
        & (edges <= 74)
        & (np.max(grad[55:76], 0) > 18)
        & (x >= 32)
        & (x < 160)
    )
    zmax = nd.gaussian_filter1d(np.interp(x, x[good], edges[good]), 2)
    zmin = nd.gaussian_filter1d(np.interp(x, x[zmin > 0], zmin[zmin > 0]), 2)
    print("limits", zmin[30:165:10].round(1), zmax[30:165:10].round(1))
    upper = a.mask.copy()
    upper[cut:] = False
    y0, y1 = np.flatnonzero(upper.any(1))[[0, -1]]

    def f(mask):
        return nd.distance_transform_edt(mask) - nd.distance_transform_edt(~mask)

    side = b.mask.copy()
    side[cut:] = False
    shift = (zmax + zmin) / 2
    shift -= shift.min()
    Y, X, Z = np.mgrid[y0 - 4 : y1 + 5, 23:169, 32:83]
    u = f(upper)[Y, X]
    nd.map_coordinates(f(side), [Y, Z - (shift[X] - shift.max())], order=1)
    near = np.minimum(f(side)[Y, Z], np.minimum(Z + 0.5 - zmin[X], zmax[X] - 0.5 - Z))
    if method == 0:
        w = np.minimum(u, near)
    else:
        nd.map_coordinates(f(side), [Y, Z - shift[X]], order=1)
        side_width = np.ptp(np.where(side)[1]) + 1
        d = (Z + 0.5 - zmin[X]) / (zmax[X] - zmin[X])
        h = nd.map_coordinates(
            f(side), [Y, d * side_width + np.where(side)[1].min() - 0.5], order=1
        )
        w = np.minimum(u, h)
    w = nd.gaussian_filter(w, (1.25, 1.7, 1.05))
    pts, tri, *_ = marching_cubes(w, 0.023, allow_degenerate=False)
    pts = (pts + [y0 - 4, 23, 32] - (n - 1) / 2)[:, [1, 0, 2]] * [1, -1, 1]
    obj = tm.Trimesh(pts, tri, process=False)
    if obj.volume < 0:
        obj.invert()
    mesh = tm.Trimesh(m.vertices * 96, m.faces, process=False)
    box = tm.creation.box([n * 2, n, n * 2])
    box.apply_translation([0, n - cut + 3.5, 0])
    piece = tm.boolean.difference([mesh, box], engine="manifold")
    print("cut", obj.is_volume, piece.is_volume, piece.bounds)
    out = tm.boolean.union([piece, obj], engine="manifold")
    return Mesh((out.vertices / 96).astype("f").astype(float), out.faces)


if __name__ == "__main__":
    t = "SheenChair-base"
    vs = views(t)
    m = Mesh.load(old / t / "revised.glb")
    evaluate(t, m, vs)
    for mode in (0, 1):
        trial = panel(m, vs, mode)
        trial.save(root / f"trial{mode}.glb")
        evaluate(t, trial, vs)
