"""Protect thin features and high-curvature edges during alternating Laplacian steps."""

import numpy as np
from body_mirror import ramp
from scipy.sparse import coo_matrix, diags

from viewsculpt import Mesh
from viewsculpt.mesh import normals


def fair(m, fixed, steps, angle=0.4, reverse=0.49):
    v = m.vertices * 96
    f = m.faces
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    n = normals(v, f)
    length = np.linalg.norm(v[i] - v[j], axis=1)
    diff = np.linalg.norm(n[i] - n[j], axis=1)
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    W = diags(1 / np.maximum(adj.sum(1).A1, 1)) @ adj
    edge = np.zeros(len(v))
    np.maximum.at(edge, i, diff)
    hold = ramp((edge - angle * 0.55) / (angle * 0.55))
    hold[fixed] = 1
    hold[np.unique(i[length < 0.2])] = 1
    hold = np.maximum(hold, W @ hold)
    w = 1 - hold[:, None]
    for _ in range(steps):
        v += 0.5 * w * (W @ v - v)
        v -= reverse * w * (W @ v - v)
    return Mesh(v / 96, f)


if __name__ == "__main__":
    from body_build import verify
    from edge_select import loss
    from filter_build import protect
    from filter_join import stats
    from filter_trial import review
    from lamp import lights, policy
    from lamp_data import truth
    from relief_probe import inputs
    from relief_score import board
    from transfer_review import samples
    from warp_trial import dest, folder, params

    m = Mesh.load(dest / "replay/candidate.glb")
    _, v, _ = inputs("otter", "drift", "candidate")
    gt = truth("otter")
    refs = dict(samples(gt))
    models = {"Target": gt, "Warp": m}
    with policy(True):
        light = lights(m, v)
    base = loss(m, v, light)
    fixed = protect(m, *params(folder)[2:])
    for i, opts in enumerate(
        [
            (4, 0.4, 0.49),
            (10, 0.4, 0.49),
            (12, 0.6, 0.45),
            (20, 0.75, 0.45),
            (12, 0.4, 0.28),
            (30, 0.4, 0.45),
        ]
    ):
        obj = fair(m, fixed, *opts)
        key = "fair" + str(i)
        path = dest / (key + ".glb")
        obj.save(path)
        obj = Mesh.load(path)
        try:
            verify(obj)
        except ValueError as e:
            print(key, str(e)[:50], flush=True)
            continue
        gain = base - loss(obj, v, light)
        print(
            key,
            gain.round(),
            round(gain.sum()),
            review(obj, refs).round(5),
            stats(obj),
            flush=True,
        )
        if i in (1, 3, 4):
            models[key] = obj
    board(models, dest / "fair.png", (-5, 31, 44), (0, 38, -55))
