"""Optional shared-light clay refinement for registered orthographic inputs."""

import numpy as np
from scipy import ndimage as nd

from ..mesh import Mesh
from ..mesh.surface import guard
from .clay_grid import deform
from .clay_math import pooled_light


def gaps(mask):
    labels, n = nd.label(nd.binary_fill_holes(mask) & ~mask)
    for i in np.flatnonzero(np.bincount(labels.ravel()) >= 12):
        if i:
            yield labels == i


def evaluate(mesh, views, data, holes):
    errors = []
    overlap = []
    filled = []
    for view, (_, img, inner, lit, dark), missing in zip(
        views, data, holes, strict=True
    ):
        depth, normal = mesh.render(view.name, len(img))
        mask = np.isfinite(depth)
        pred = np.maximum(normal @ lit[:3] + lit[3], normal @ dark[:3] + dark[3])
        errors.append(
            np.where(
                mask ^ view.mask,
                50.0,
                np.where(mask & inner, np.minimum(abs(pred - img), 60.0), 0.0),
            ).sum()
        )
        overlap.append((mask & view.mask).sum() / (mask | view.mask).sum())
        filled.extend(mask[h].mean() for h in missing)
    return np.array(errors), np.array(overlap), np.array(filled)


def reflected_data(data):
    # Mirror the camera and the horizontal component of both lighting models.
    reflect = np.diag([-1, 1, 1])
    flip = np.array([-1, 1, 1, 1])
    return [
        (reflect @ r @ reflect, img[:, ::-1], mask[:, ::-1], lit * flip, dark * flip)
        for r, img, mask, lit, dark in data
    ]


def select(mesh, views, *, polish=False, mirror=False):
    data = []
    samples = []
    holes = []
    n = len(views[0].mask)
    fixed = np.zeros(len(mesh.vertices), bool)
    for view in views:
        img = view.rgb.mean(2)
        mask = nd.binary_erosion(view.mask)
        depth, norm = mesh.render(view.name, n)
        valid = mask & np.isfinite(depth)
        if valid.sum() < 24 or img[valid].std() < 2:
            raise ValueError(
                "Clay refinement requires visible diffuse shading in each view"
            )
        samples.append((norm[valid], img[valid]))
        data.append((view.R, img, mask))
        holes.append(list(gaps(view.mask)))
        if holes[-1]:
            x, y, _ = (mesh.vertices @ view.R.T * (n / 2)).T
            distance = nd.distance_transform_edt(~np.logical_or.reduce(holes[-1]))
            fixed |= (
                nd.map_coordinates(
                    distance, [(n - 1) / 2 - y, (n - 1) / 2 + x], order=1, cval=n
                )
                < 3
            )
    light = pooled_light(samples)
    data = [(*row, *light) for row in data]
    base, iou, covered = evaluate(mesh, views, data, holes)
    winner = mesh
    best = 0
    report = dict(
        selected=0,
        pinned=int(fixed.sum()),
        initial_iou=iou.tolist(),
        initial_gaps=covered.tolist(),
        trials=[],
    )
    levels = (7, 4, 2.5, 1.5) if polish else (8, 5, 3, 2)
    observations = data + reflected_data(data) if mirror else data
    for level, r in zip(
        levels,
        deform(
            mesh,
            views,
            observations,
            levels=levels,
            rate=0.09 if polish else 0.16,
            steps=20,
            edge=600,
            tv=100,
            fixed=fixed,
        ),
        strict=True,
    ):
        v = r.vertices
        if fixed.any():
            v = v.copy()
            v[fixed] = mesh.vertices[fixed]
        v, stats = guard(mesh.vertices, v, mesh.faces)
        candidate = Mesh(v, mesh.faces)
        err, overlap, filled = evaluate(candidate, views, data, holes)
        gain = base - err
        ok = bool(
            gain.sum() > best
            and gain.min() >= -0.04 * gain.sum()
            and np.all(overlap >= np.maximum(0.94, iou - 0.002))
            and np.all(filled <= 0.5)
        )
        report["trials"].append(
            dict(
                level=level,
                gain=gain.tolist(),
                iou=overlap.tolist(),
                gaps=filled.tolist(),
                surface=stats,
                accepted=ok,
            )
        )
        if ok:
            best = gain.sum()
            winner = candidate
            report["selected"] = level
    return winner.vertices, report


def measure(mesh, views):
    """Compare final meshes using disjoint blocks to fit and test illumination."""
    n = len(views[0].mask)
    y, x = np.indices((n, n))
    held = (x // 12 + 2 * (y // 12)) % 4
    samples = []
    for view in views:
        z, g = mesh.render(view.name, n)
        mask = np.isfinite(z)
        inside = mask & nd.binary_erosion(view.mask)
        samples.append((g, view.rgb.mean(2), inside, mask ^ view.mask))
    error = 0.0
    for j in range(4):
        train = [(g[m & (held != j)], img[m & (held != j)]) for g, img, m, _ in samples]
        lit, dark = pooled_light(train)
        for g, img, m, miss in samples:
            use = m & (held == j)
            pred = np.maximum(g[use] @ lit[:3] + lit[3], g[use] @ dark[:3] + dark[3])
            error += (
                np.minimum(abs(pred - img[use]), 60.0).sum()
                + 50.0 * (miss & (held == j)).sum()
            )
    return float(error)


def relight(mesh, views, error, *, mirror=False):
    """Re-estimate lighting after large motions, then refine at smaller steps."""
    try:
        vertices, report = select(mesh, views, polish=True, mirror=mirror)
        candidate = Mesh(vertices, mesh.faces)
        after = measure(candidate, views) if report["selected"] else error
        accepted = bool(np.isfinite(after) and after < 0.99 * error)
        report.update(
            before=error, after=after if np.isfinite(after) else None, accepted=accepted
        )
        return (candidate if accepted else mesh), report
    except ValueError as exc:
        return mesh, dict(accepted=False, reason=str(exc)[:180])


def bilateral(views):
    """Require the front, back and overhead outlines to agree with reflection."""
    masks = {v.name: v.mask for v in views}
    for name in ("front", "back", "top"):
        m = masks[name]
        if np.count_nonzero(m ^ m[:, ::-1]) > 0.002 * m.sum():
            return False
    return True


def dominant(mesh, views):
    """Rescue a failed support mesh only if detached shells are negligible."""
    import trimesh

    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    if not tm.is_volume or not 2 <= tm.body_count <= 32:
        raise ValueError("No small isolated volumes")
    parts = tm.split(only_watertight=False, repair=False)
    if len(parts) != tm.body_count or not all(part.is_volume for part in parts):
        raise ValueError("Invalid detached shells")
    main = max(parts, key=lambda part: part.volume)
    lost = float(1 - main.volume / tm.volume)
    if lost > 0.001 or main.area < 0.99 * tm.area:
        raise ValueError("Substantial disconnected geometry")
    candidate = Mesh(np.asarray(main.vertices), np.asarray(main.faces))
    removed = {}
    for v in views:
        n = len(v.mask)
        before = np.isfinite(mesh.render(v.name, n)[0])
        after = np.isfinite(candidate.render(v.name, n)[0])
        missing = v.mask & before & ~after
        removed[v.name] = int(missing.sum())
        if missing.sum() > 0.002 * v.mask.sum():
            raise ValueError("Detached shell contributes to the silhouette")
        if missing.any():
            labels, _ = nd.label(v.mask)
            if not np.isin(labels[missing], labels[after]).all():
                raise ValueError("Would remove a separate silhouette")
    return candidate, dict(
        volume_fraction=lost, removed_pixels=removed, shells=len(parts) - 1
    )


def choose(views, build):
    """Compare volume initializations without repeating model prediction."""
    import trimesh

    size = len(views[0].mask)
    record = {}
    winner = None
    best = np.inf
    from .occlusion import discontinuity

    modes = ["support", "standard"]
    if any(discontinuity(v) for v in views):
        modes.append("occlusion")
    from .branches import proposal

    if proposal(views) is not None:
        modes.extend(("branches", "tracks"))
    mirror = "occlusion" in modes and bilateral(views)
    from .limbs import route

    # Retain the best pre-existing candidate, including both fallback methods.
    modes.extend(("dominant", "connection", "bilateral"))
    if route(views) is not None:
        modes.append("limbs")
    for mode in modes:
        if mode == "bilateral":
            if winner is not None:
                v, f, history, extra = winner
                key = extra["initialization"]
                if key != "tracks" and extra["clay"]["selected"]:
                    obj, extra["relight"] = relight(Mesh(v * 2 / size, f), views, best)
                    if extra["relight"]["accepted"]:
                        best = extra["relight"]["after"]
                        record[key]["error"] = best
                        winner = obj.vertices * (size / 2), f, history, extra
            if not mirror:
                continue
        if mode in ("dominant", "connection") and winner is not None:
            continue
        try:
            v, f, history, extra = build(mode)
            m = Mesh(v * 2 / size, f)
            tm = trimesh.Trimesh(m.vertices, f, process=False)
            if not tm.is_volume or tm.body_count != 1:
                raise ValueError("Clay requires one closed volume")
            if mode == "bilateral":
                vertices, report = select(m, views, mirror=True)
            else:
                vertices, report = select(m, views)
            obj = Mesh(vertices, f)
            error = measure(obj, views)
            if not np.isfinite(error):
                raise ValueError("Nonfinite lighting error")
            if mode == "bilateral":
                obj, extra["relight"] = relight(obj, views, error, mirror=True)
                vertices = obj.vertices
                error = measure(obj, views)
            if mode == "limbs":
                # This candidate skipped the single-depth step. Refit illumination
                # at most twice, stopping as soon as held-block error plateaus.
                extra["polish"] = []
                for _ in range(2):
                    obj, stats = relight(obj, views, error)
                    extra["polish"].append(stats)
                    if not stats["accepted"]:
                        break
                    vertices, error = obj.vertices, stats["after"]
            record[mode] = dict(
                error=error, level=report["selected"], euler=int(tm.euler_number)
            )
            sparse = False
            if (
                mode == "limbs"
                and extra["limbs"]["shading"] is not None
                and winner is not None
                and error >= best
            ):
                from .limbs import prefer_sparse

                previous = Mesh(winner[0] * 2 / size, winner[1])
                tie = prefer_sparse(previous, obj, views, error - best)
                record[mode]["area_comparison"] = tie
                sparse = tie["accepted"]
            if error < best or sparse:
                best = error
                extra.update(fusion="clay", initialization=mode, clay=report)
                winner = vertices * (size / 2), f, history, extra
        except ValueError as e:
            record[mode] = dict(reason=str(e)[:180])
    from .sweep import compete

    if winner is None:
        rescue = compete(views, None)
        if rescue is None:
            raise ValueError(f"Clay reconstruction failed: {record}")
        rescue[3]["comparison"].update(record)
        return rescue
    from ..refinement.detail import refine_detail

    v, f, history, extra = winner
    try:
        obj, extra["surface_detail"] = refine_detail(Mesh(v * 2 / size, f), views, best)
        if extra["surface_detail"]["selected"]:
            winner = obj.vertices * (size / 2), f, history, extra
    except (ValueError, np.linalg.LinAlgError) as exc:
        extra["surface_detail"] = dict(selected=None, reason=str(exc)[:180])
    from ..refinement.envelope import rebuild

    v, f, history, extra = winner
    try:
        obj, extra["envelope"] = rebuild(Mesh(v * 2 / size, f), views)
        if extra["envelope"]["selected"]:
            winner = obj.vertices * (size / 2), obj.faces, history, extra
    except (ValueError, np.linalg.LinAlgError) as exc:
        extra["envelope"] = dict(selected=0, reason=str(exc)[:180])
    from ..geometry.grooves import restore

    v, f, history, extra = winner
    try:
        obj, extra["grooves"] = restore(Mesh(v * 2 / size, f), views)
        if extra["grooves"]["selected"]:
            winner = obj.vertices * (size / 2), obj.faces, history, extra
    except (ValueError, np.linalg.LinAlgError) as exc:
        extra["grooves"] = dict(selected=False, reason=str(exc)[:180])
    from ..geometry.arches import refine as refine_arch
    from ..refinement.normal_fit import refine as refine_normals
    from ..refinement.normal_fit import symmetric

    v, f, history, extra = winner
    initial = Mesh(v * 2 / size, f)
    # If the reflected solution fails, keep the original one-sided candidate available.
    for reflect in (True, False) if symmetric(views) else (False,):
        try:
            obj, report = refine_arch(initial, views, mirror=reflect)
        except (ValueError, np.linalg.LinAlgError) as exc:
            report = dict(selected=False, reason=str(exc)[:180])
        extra["arches"] = report
        if report["selected"]:
            winner = obj.vertices * (size / 2), obj.faces, history, extra
            break
        if report.get("stage") == "profile":
            break
        if reflect:
            extra["reflected_arch_trial"] = report

    if extra["arches"].get("mirror") and extra["arches"]["selected"]:
        extra["normal_fit"] = dict(selected=True, stage="arches")
    else:
        v, f, history, extra = winner
        try:
            obj, extra["normal_fit"] = refine_normals(Mesh(v * 2 / size, f), views)
            if extra["normal_fit"]["selected"]:
                winner = obj.vertices * (size / 2), obj.faces, history, extra
        except (ValueError, np.linalg.LinAlgError) as exc:
            extra["normal_fit"] = dict(selected=False, reason=str(exc)[:180])
    independent = extra["arches"].get("check_sections", False)
    if "foot_row" in extra["arches"] or independent:
        from ..geometry.inner import refine, without_belly

        complete_inner = without_belly if independent else refine

        v, f, history, extra = winner
        try:
            obj, extra["inner"] = complete_inner(Mesh(v * 2 / size, f), views)
            if extra["inner"]["selected"]:
                winner = obj.vertices * (size / 2), obj.faces, history, extra
        except (ValueError, np.linalg.LinAlgError) as exc:
            extra["inner"] = dict(selected=False, reason=str(exc)[:180])
    winner[3]["comparison"] = record
    return compete(views, winner)
