import numpy as np
from albedo77 import c, root, tags
from albedo77_extra import extra
from albedo77_score import assess, save
from scipy.sparse import coo_matrix

from viewsculpt import Mesh, albedo, prepare
from viewsculpt.images import unit
from viewsculpt.mesh import normals


def smooth(v, f):
    N = normals(v, f)
    a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
    adj = coo_matrix(
        (np.exp(-np.sum((N[a] - N[b]) ** 2, 1) / 0.6), (a, b)), shape=(len(N), len(N))
    ).tocsr()
    deg = np.maximum(adj.sum(1).A, 1e-7)
    for _ in range(7):
        N = unit(0.3 * N + 0.7 * (adj @ N) / deg)
    return N


albedo.normals = smooth
rows = []
for t in tags + list(extra):
    p = root / t
    m = Mesh.load(p / "standard.glb")
    images = c.images(t) if t in tags else {k: p / (k + ".png") for k in c.names}
    cols, info = albedo.solve(
        m.vertices * 96,
        m.faces,
        sorted(prepare(images, 192, aligned=True), key=lambda v: v.name),
    )
    Mesh(m.vertices, m.faces, cols if cols is not None else m.colors).save(
        p / "smooth.glb", srgb=True
    )
    r = assess(t, "smooth", extra.get(t))
    rows.extend(r)
    print(
        t,
        info["selected"],
        np.round(
            np.mean([[x[k] for k in ["mae", "scaled", "relit"]] for x in r[5:]], 0), 2
        ),
        flush=True,
    )
save(root / "smooth.csv", rows)
