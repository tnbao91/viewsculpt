"""Replace front-facing relief inside a supported curved region."""

import numpy as np
import trimesh
from body_field import native, shell
from body_mirror import ramp
from lod_repair import decimate, fix
from part_build import solid

from viewsculpt import Mesh


def ball(p, sub):
    t = trimesh.creation.icosphere(subdivisions=sub)
    return native(Mesh((t.vertices * p[3:] + p[:3]) / 96, t.faces))


def compose(
    m, head, parts, supports, limit=0.5, margin=0, reach=None, clear=False, protect=0
):
    v = m.vertices * 96
    rel = (v - head[:3]) / head[3:]
    dist = np.linalg.norm(rel, axis=1)
    z = rel[:, 2]
    weight = ramp((z - limit + 0.21) / 0.28)
    # Keep protruding geometry outside the fitted patch.
    weight *= ramp((1.57 - dist) / 0.21)
    if reach is not None:
        from scipy.sparse import coo_matrix

        i, j = m.faces.ravel(), np.roll(m.faces, 1, axis=1).ravel()
        A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
        # Protect appendages near the candidate surface even when they curve back.
        boundary = ramp(((dist - 1) * head[3:].mean() - reach) / 2)
        for _ in range(4):
            boundary = np.maximum(boundary, A @ boundary / np.maximum(A.sum(1).A1, 1))
        weight = 1 - boundary
        for q in [*supports]:
            weight = np.maximum(
                weight, ramp((1.65 - np.linalg.norm((v - q[:3]) / q[3:], axis=1)) / 0.5)
            )
        for q in parts:
            from part_fit import shape

            c, Q = shape(q[:7], q[7], 192)
            weight = np.maximum(
                weight,
                ramp(
                    (
                        1.85
                        - np.linalg.norm(
                            (v - c) @ np.linalg.inv(np.linalg.cholesky(Q).T), axis=1
                        )
                    )
                    / 0.65
                ),
            )
        if clear:
            weight = np.maximum(
                weight,
                ramp((z - 0.51) / 0.13)
                * ramp((1.41 - dist) / 0.15)
                * ramp((rel[:, 1] + 0.88) / 0.10),
            )
        weight *= ramp((dist - 0.45) / 0.2)
    if protect:
        weight *= ramp((protect - abs(rel[:, 1])) / 0.20)
    target = rel / np.maximum(0.001, dist[:, None]) * (head[3:] - margin) + head[:3]
    out = fix(Mesh((v + weight[:, None] * (target - v)) / 96, m.faces))[0]
    base = native(out)
    if margin:
        cap = ball(head, 5)
        if protect:
            t = trimesh.creation.icosphere(subdivisions=5)
            inset = ramp((abs(t.vertices[:, 1]) - protect + 0.08) / 0.18) * 0.14
            cap = native(
                Mesh(
                    (t.vertices * (1 - inset[:, None]) * head[3:] + head[:3]) / 96,
                    t.faces,
                )
            )
        base += (
            cap
            if reach is not None
            else cap.trim_by_plane((0, 0, 1), (head[2] + (limit - 0.22) * head[5]) / 96)
        )
    for p in supports:
        base += ball(p, 4)
    for q in parts:
        t = solid(q, 192)
        base += native(Mesh(t.vertices, t.faces))
    result = shell(base)
    a, b, c = result.vertices[result.faces.T]
    if (np.linalg.norm(np.cross(b - a, c - a), axis=1) < 2e-12).any():
        result = shell(base.simplify(1e-5))
    if len(result.faces) > 80000:
        result = decimate(result, 80000)
    return fix(result)[0]


if __name__ == "__main__":
    import json

    from body_build import verify
    from edge_select import loss
    from relief_probe import dest, inputs
    from relief_score import aggregate, board, cub, measure, targets, truth
    from relief_shell import fit, photo_fit, seed

    m, v, lighting = inputs(step="candidate")
    d = dest / "side/cub"
    ps = np.array(json.loads((d / "peaks.json").read_text())[:3])

    def estimate(q, f):
        s = seed(q, f)
        return photo_fit(m, v, lighting, fit(m, s, s[3] * 0.08))

    head = estimate(ps[:2].mean(0), 6)
    cap = estimate(ps[2], 1.8)
    print(head, cap, flush=True)
    models = {"Target": truth("cub"), "Previous": m}
    refs = targets(models["Target"], cub)
    for limit, margin in [
        (0.6, 0),
        (0.4, 0),
        (0.3, 0),
        (0.55, 1),
        (0.38, 1),
        (0.25, 1),
    ]:
        try:
            name = f"{limit}-{margin}"
            q = compose(m, head, ps, [cap], limit, margin)
            path = d / ("patch-" + name + ".glb")
            q.save(path)
            out = Mesh.load(path)
            verify(out, 2)
            gain = loss(m, v, lighting) - loss(out, v, lighting)
            print(
                name,
                gain.round(1),
                gain.sum().round(1),
                dict(aggregate(measure(out, refs))),
                flush=True,
            )
            models[name] = out
        except ValueError as e:
            print(name, str(e)[:100])
    board(models, dest / "patch.png")
