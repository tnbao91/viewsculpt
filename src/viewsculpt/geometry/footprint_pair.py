"""Resolve ghost intersections of four straight rectangular support projections."""

from itertools import permutations

import numpy as np
import trimesh

from ..fusion.multiview import topology
from ..inputs.images import ROT
from ..mesh import Mesh, rotation
from ..mesh.surface import conflicts
from .contour import errors
from .rim_depth import frames, inclined
from .sections import spans


def layout(group, cut, width):
    a, b = [v.mask for v in group[:2]]
    n = len(a)
    broad = [np.flatnonzero(mask.sum(1) > n / 3) for mask in (a, b)]
    if any(not len(rows) for rows in broad):
        raise ValueError("Missing platform")
    base = max(rows[-1] for rows in broad) + 1
    end = np.flatnonzero(a.any(1))[-1] + 1
    if end - base < max(10, n * 0.12) or base - cut < 8:
        raise ValueError("Short supports")
    for i, mask in enumerate((a, b)):
        if not np.array_equal(mask[base:], group[i + 2].mask[base:, ::-1]):
            raise ValueError("Conflicting feet")
        if (mask[base : end - 1] != mask[end - 4]).any():
            raise ValueError("Nonuniform support")
    x, z = [spans(q[end - 4]) for q in (a, b)]
    if len(x) != 4 or len(z) != 4:
        raise ValueError("Need four isolated spans")
    widths = np.diff(np.vstack((x, z)), axis=1)
    if widths.min() < 3 or widths.max() > min(n * 0.09, widths.min() * 1.6):
        raise ValueError("Incompatible support widths")
    line = inclined(group, cut, width)
    if line is None:
        raise ValueError("No independent axis")
    theta = np.arctan(line[1] - line[0])
    if abs(theta) > 0.60:
        raise ValueError("Ill-conditioned footprint")
    R = rotation(np.rad2deg(theta))

    def cost(ids):
        v = np.c_[x.mean(1) - n / 2, np.zeros(4), z[list(ids)].mean(1) - n / 2] @ R
        return sum(
            np.linalg.norm(np.diff(np.sort(v[:, i]).reshape(2, 2))) for i in [0, 2]
        )

    matches = sorted((cost(idx), idx) for idx in permutations(range(4)))
    err, perm = matches[0]
    if err > 2 or matches[1][0] < err + 4:
        raise ValueError("Uncertain pairing")
    legs = []
    for i, j in enumerate(perm):
        ends = [
            1 + np.flatnonzero(mask[:, slice(*run)].any(1))[-1]
            for mask, run in [(a, x[i]), (b, z[j])]
        ]
        if ends[0] != ends[1] or ends[0] not in (end - 1, end):
            raise ValueError("Inconsistent endpoint")
        dims = np.linalg.solve(
            abs(R[np.ix_([0, 2], [0, 2])]), [np.ptp(x[i]), np.ptp(z[j])]
        )
        if dims.min() < 2 or dims.max() > dims.min() * 2:
            raise ValueError("Unstable width")
        legs.append((x[i].mean() - n / 2, z[j].mean() - n / 2, ends[0], dims))
    return (
        base,
        R,
        legs,
        dict(
            permutation=list(perm),
            residual=float(err),
            alternative=float(matches[1][0]),
        ),
    )


def repair(m, views):
    for name, group, _, cut, width in frames(views, max_ratio=1.0):
        try:
            base, R, legs, info = layout(group, cut, width)
        except ValueError:
            continue
        if topology(m.vertices, m.faces)[0] != 1:
            raise ValueError("Separate components")
        n = len(group[0].mask)
        obj = trimesh.Trimesh(
            m.vertices @ ROT[name].T * (n / 2), m.faces, process=False
        )
        mid = (base + min(row[2] for row in legs)) / 2
        section = obj.section([0, 1, 0], [0, n / 2 - mid, 0])
        if section is None or len(section.discrete) <= 4:
            continue
        # Keep the cut between the same two pixel centers. Retry if it
        # nearly coincides with a vertex and produces a degenerate sliver.
        for shift in (0.44, 0.19, -0.11):
            tool = trimesh.creation.box([2 * n, n, 2 * n]).apply_translation(
                [0, -base + shift, 0]
            )
            pieces = [trimesh.boolean.difference([obj, tool], engine="manifold")]
            for x, z, end, dims in legs:
                foot = trimesh.creation.box([dims[0], end - base + 8, dims[1]])
                foot.vertices = foot.vertices @ R.T + [
                    x,
                    n / 2 - (end + base - 8) / 2,
                    z,
                ]
                pieces.append(foot)
            merged = trimesh.boolean.union(pieces, engine="manifold")
            q = Mesh(
                (merged.vertices @ ROT[name] * (2 / n)).astype("f").astype(float),
                merged.faces,
            )
            if topology(q.vertices, q.faces) != topology(m.vertices, m.faces) or len(
                conflicts(q.vertices, q.faces)[0]
            ):
                continue
            before = [int(e.sum()) for e in errors(m, views)]
            after = [int(e.sum()) for e in errors(q, views)]
            if any(u > v for u, v in zip(after, before)):
                continue
            return q, dict(
                **info,
                axis=name,
                cut_shift=shift,
                selected=True,
                before=before,
                mask_errors=after,
                previous_sections=len(section.discrete),
            )
    return m, dict(selected=False)
