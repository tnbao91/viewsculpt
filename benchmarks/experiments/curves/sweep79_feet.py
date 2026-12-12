"""Experimental support pairing. Separate from the installed reconstruction."""

from itertools import permutations

import numpy as np
import trimesh
from link78_score import samples, score
from sweep79_blind import fresh
from sweep79_check import Mesh, c, frames, prepare, root

from viewsculpt.contour import errors
from viewsculpt.mesh import rotation
from viewsculpt.multiview import topology
from viewsculpt.rim_depth import inclined
from viewsculpt.sections import spans
from viewsculpt.surface import conflicts


def fit(p):
    vs = prepare({k: p / (k + ".png") for k in c.names}, 192, aligned=True)
    a, b = [q.mask for q in vs[:2]]
    name, group, start, cut, width = next(frames(vs))
    assert name == "front"
    line = inclined(group, cut, width)
    if line is None:
        raise ValueError("unknown layout")
    theta = np.arctan(line[1] - line[0])
    R = rotation(np.rad2deg(theta))
    end = np.flatnonzero(a.any(1))[-1] + 1
    base = max(np.flatnonzero(q.sum(1) > 64)[-1] for q in [a, b]) + 1
    x, z = [spans(q[end - 4]) for q in [a, b]]
    if len(x) != 4 or len(z) != 4:
        raise ValueError("unsupported")

    def cost(ids):
        v = np.c_[x.mean(1) - 96, np.zeros(4), z[list(ids)].mean(1) - 96] @ R
        return sum(
            np.linalg.norm(np.diff(np.sort(v[:, i]).reshape(2, 2))) for i in [0, 2]
        )

    matches = sorted((cost(idx), idx) for idx in permutations(range(4)))
    err, perm = matches[0]
    print(p.name, round(err, 2), perm, round(matches[1][0], 2))
    if err > 2 or matches[1][0] < err + 4:
        raise ValueError("Uncertain pairing")
    m = Mesh.load(p / "final.glb")
    obj = trimesh.Trimesh(m.vertices * 96, m.faces, process=False)
    tool = trimesh.creation.box([300, 200, 300]).apply_translation(
        [0, 96 - base - 100 + 0.44, 0]
    )
    upper = trimesh.boolean.difference([obj, tool], engine="manifold")
    pieces = [upper]
    for i, j in enumerate(perm):

        def length(mask, run):
            return 1 + np.flatnonzero(mask[:, slice(*run)].any(1))[-1]

        end_x, end_z = length(a, x[i]), length(b, z[j])
        if end_x != end_z:
            raise ValueError("Inconsistent endpoint")
        end = end_x
        dims = np.linalg.solve(
            abs(R[np.ix_([0, 2], [0, 2])]), [x[i, 1] - x[i, 0], z[j, 1] - z[j, 0]]
        )
        foot = trimesh.creation.box([dims[0], end - base + 8, dims[1]])
        foot.vertices = foot.vertices @ R.T + [
            x[i].mean() - 96,
            96 - (end + base - 8) / 2,
            z[j].mean() - 96,
        ]
        pieces.append(foot)
    u = trimesh.boolean.union(pieces, engine="manifold")
    q = Mesh((u.vertices / 96).astype("f").astype(float), u.faces)
    print(
        topology(q.vertices, q.faces),
        len(conflicts(q.vertices, q.faces)[0]),
        [int(x.sum()) for x in errors(m, vs)],
        [int(x.sum()) for x in errors(q, vs)],
    )
    q.save(p / "paired.glb")
    ref = Mesh.load(p / "truth.glb")
    for v in [m, q]:
        stats = [
            score(x, y)
            for (_, x), (_, y) in zip(list(samples(ref))[5:], list(samples(v))[5:])
        ]
        print(
            np.mean(
                [[s[k] for k in ["depth_mae", "iou", "normal_deg"]] for s in stats],
                axis=0,
            )
        )


if __name__ == "__main__":
    for t in [*fresh, "Tilted", "Slant-base", "Screen"]:
        try:
            fit(root / t)
        except (ValueError, FileNotFoundError) as e:
            print(t, e)
