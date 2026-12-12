"""Reconnect small gaps when an observed thin strand spans separated components."""

import numpy as np
import trimesh

from ..fusion.multiview import topology
from ..mesh import Mesh
from ..mesh.surface import conflicts
from .contour import errors


def propose(m, views):
    n = len(views[0].mask)
    obj = trimesh.Trimesh(m.vertices * n / 2, m.faces, process=False)
    if obj.body_count != 2:
        raise ValueError("Needs two components")
    pieces = sorted(obj.split(only_watertight=False), key=lambda t: t.volume)
    if len(pieces) != 2 or pieces[0].volume < 10:
        raise ValueError("Unresolved fragment")
    sub, main = pieces
    for sign in (1, -1):
        h = sub.vertices[:, 1] * sign
        tip = sub.vertices[h > h.max() - 1.3]
        if np.ptp(tip[:, [0, 2]], axis=0).max() > 6:
            continue
        start = tip.mean(0)
        tris = main.triangles
        possible = (
            (tris.min(1)[:, [0, 2]] <= start[[0, 2]] + 2.8)
            & (tris.max(1)[:, [0, 2]] >= start[[0, 2]] - 2.8)
        ).all(1)
        tris = tris[possible]
        if not len(tris):
            continue
        near = trimesh.triangles.closest_point(tris, np.tile(start, (len(tris), 1)))
        near = near[
            (np.linalg.norm((near - start)[:, [0, 2]], axis=1) < 2.8)
            & (sign * near[:, 1] > h.max())
        ]
        if not len(near):
            continue
        end = (sign * near[:, 1]).min()
        gap = end - h.max()
        if not 2.5 < gap < min(26, 0.14 * n):
            continue
        # A second camera may hide the thread. Require opposing masks to
        # agree in at least one unobstructed projection.
        coords = (n - 1) / 2 - np.arange(n)
        rows = np.flatnonzero((sign * coords > h.max()) & (sign * coords < end))
        vs = {q.name: q for q in views}
        widths = []
        axis = start.copy()
        paths = {}
        for dim, key, opp in [(0, "front", "back"), (2, "left", "right")]:
            mask = vs[key].mask & vs[opp].mask[:, ::-1]
            missed = (
                mask
                & ~np.isfinite(m.render(key, n)[0])
                & ~np.isfinite(m.render(opp, n)[0])[:, ::-1]
            )
            support = []
            for j in rows:
                hit = np.flatnonzero(mask[j] & (abs(-coords - start[dim]) < 3.5))
                if 1 <= len(hit) <= 3 and missed[j, hit].all():
                    support.append([coords[j], -coords[hit].mean(), len(hit)])
            if len(support) < max(3, 0.55 * len(rows)):
                continue
            height, pos, w = np.asarray(support).T
            if np.ptp(pos) > 1.5:
                continue
            axis[dim] = pos.mean()
            paths[dim] = (height[::-1], pos[::-1])
            widths.append(float(np.median(w)))
        if not widths:
            continue
        radius = max(0.48, min(widths) / 2 - 0.02)
        a, b = axis.copy(), axis.copy()
        a[1] = sign * (h.max() - 1.7)
        b[1] = sign * (end + 2)
        # Keep a continuous centerline while respecting fractional pixel coverage.
        levels = np.sort(np.r_[a[1], coords[rows], b[1]])
        steps = 16
        phase = 2 * np.pi * np.arange(steps) / steps
        rings = np.broadcast_to(axis, (len(levels), steps, 3)).copy()
        rings[:, :, 1] = levels[:, None]
        for dim, (heights, positions) in paths.items():
            shift = np.interp(levels, heights, positions) - axis[dim]
            rings[:, :, dim] += 0.4 * shift[:, None]
        rings[:, :, 0] += radius * np.cos(phase)
        rings[:, :, 2] += radius * np.sin(phase)
        f = []
        for r in range(len(levels) - 1):
            for k in range(steps):
                i = r * steps + k
                j = r * steps + (k + 1) % steps
                f.extend([(i, i + steps, j), (j, i + steps, j + steps)])
        last = (len(levels) - 1) * steps
        for i in range(1, steps - 1):
            f.extend([(0, i, i + 1), (last, last + i + 1, last + i)])
        tube = trimesh.Trimesh(rings.reshape(-1, 3), f, process=False)
        if tube.volume < 0:
            tube.invert()
        yield tube, dict(start=a.tolist(), end=b.tolist(), radius=radius)


def connect(m, views):
    n = len(views[0].mask)
    start = topology(m.vertices, m.faces)
    if start[0] != 2:
        raise ValueError("Expected two components")
    before = [int(a.sum()) for a in errors(m, views)]
    for tool, info in propose(m, views):
        base = trimesh.Trimesh(m.vertices * n / 2, m.faces, process=False)
        out = trimesh.boolean.union([base, tool], engine="manifold")
        v = (out.vertices * 2 / n).astype("f").astype(float)
        f = out.faces
        if topology(v, f) != (1, start[1]) or len(conflicts(v, f)[0]):
            continue
        candidate = Mesh(v, f)
        after = [int(a.sum()) for a in errors(candidate, views)]
        if any(a > b for a, b in zip(after, before)) or sum(before) - sum(after) < 2:
            continue
        return candidate, dict(**info, selected=True, before=before, mask_errors=after)
    raise ValueError("No confirmed thin connection")


def recover_panel_or_strand(m, views):
    """A change in connectivity requires local evidence and all-view checks."""
    try:
        import manifold3d  # noqa: F401
        from igl.predicates import find_self_intersections  # noqa: F401

        from .crossbar import correct

        parts, handles = topology(m.vertices, m.faces)
        if parts == 2:
            trial, report = connect(m, views)
            method = "strand"
        elif parts == 1 and handles <= 1:
            try:
                trial, report = correct(m, views)
            except ValueError:
                from .rim_depth import recover

                trial, report = recover(m, views)
            method = "rim" if "rim" in report else "panel"
        elif parts == 1:
            from .rim_depth import recover

            trial, report = recover(m, views, allow_rebuild=False)
            method = "rim"
        else:
            raise ValueError("Unsupported component count or genus")
        after = topology(trial.vertices, trial.faces)
        report.update(
            method=method,
            parts=after[0],
            handles=after[1],
            original_parts=parts,
            original_handles=handles,
        )
        return trial, report
    except (ImportError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return m, dict(selected=False, reason=str(exc)[:160])


def finish(m, views):
    trial, report = recover_panel_or_strand(m, views)
    try:
        import manifold3d  # noqa: F401
        from igl.predicates import find_self_intersections  # noqa: F401

        from .footprint_pair import repair

        if report.get("method") == "strand" or len(views) != 5:
            return trial, report
        paired, info = repair(trial, views)
        if info["selected"]:
            parts, handles = topology(paired.vertices, paired.faces)
            if report["selected"]:
                report.update(feet=info, mask_errors=info["mask_errors"])
            else:
                report = dict(
                    **info,
                    method="feet",
                    parts=parts,
                    handles=handles,
                    original_parts=parts,
                    original_handles=handles,
                )
            trial = paired
        from .round_profile import refine

        result, profile = refine(trial, views)
        if profile is not None:
            parts, handles = topology(result.vertices, result.faces)
            if not report["selected"]:
                report = dict(
                    selected=True,
                    method="profile",
                    parts=parts,
                    handles=handles,
                    original_parts=topology(trial.vertices, trial.faces)[0],
                    original_handles=topology(trial.vertices, trial.faces)[1],
                    before=profile["before"],
                )
            report.update(
                parts=parts,
                handles=handles,
                profile=profile,
                mask_errors=profile["mask_errors"],
            )
            return result, report
    except (ImportError, RuntimeError, ValueError, np.linalg.LinAlgError):
        pass
    return trial, report
