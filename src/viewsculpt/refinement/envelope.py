"""Rebuild a connected surface from filtered first hits in five projections."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from ..fusion.clay_math import pooled_light
from ..geometry.volume import lifted, signed
from ..mesh import Mesh
from ..mesh.surface import guard


def evidence(mesh, views):
    """Look for unresolved shading and depth breaks with little image contrast."""
    samples = []
    jumps = 0
    for view in views:
        img = view.rgb.mean(2)
        z, g = mesh.render(view.name, len(img))
        m = nd.binary_erosion(view.mask) & np.isfinite(z)
        samples.append((g[m], img[m]))
        for axis in (0, 1):
            step = abs(np.diff(np.where(m, z, np.nan), axis=axis))
            jumps += np.count_nonzero(
                (step > len(img) / 32) & (abs(np.diff(img, axis=axis)) < 10)
            )
    lit, dark = pooled_light(samples)
    g, b = [np.concatenate(x) for x in zip(*samples)]
    err = abs(np.maximum(g @ lit[:3] + lit[3], g @ dark[:3] + dark[3]) - b)
    return dict(residual=float(np.mean(err > 15)), jumps=jumps / len(b))


def envelope(mesh, views):
    n = len(views[0].mask)
    field = np.full((n, n, n), 3, "f")
    radius = max(1, round(n / 96))
    for view in views:
        z, _ = mesh.render(view.name, n)
        valid = np.isfinite(z)
        if not valid.any():
            raise ValueError("No visible surface")
        # Extend to neighboring rays before taking the median so background
        # values cannot eat into the silhouette. Masks remain hard constraints.
        nearest = nd.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        depth = nd.median_filter(z[tuple(nearest)], size=2 * radius + 1)
        i = np.argmax(abs(view.R[2]))
        axis = (np.arange(n, dtype="f") - (n - 1) * 0.5).reshape(
            [n if j == i else 1 for j in range(3)]
        ) * view.R[2, i]
        cap = lifted(depth.astype("f"), view.R) - axis
        np.minimum(field, cap, out=field)
        np.minimum(field, lifted(signed(view.mask), view.R), out=field)
    field = nd.gaussian_filter(field.clip(-3, 3), 0.8)
    if field.max() <= 0 or field.min() >= 0:
        raise ValueError("No envelope")
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(field), 0.002), field), 0, allow_degenerate=False
    )
    t = trimesh.Trimesh((v.astype(float) - (n - 1) / 2) * 2 / n, f, process=False)
    parts = t.split(only_watertight=False)
    main = max(parts, key=lambda o: abs(o.volume))
    if len(main.faces) < 0.999 * len(t.faces):
        raise ValueError("Disconnected envelope")
    if main.volume < 0:
        main.invert()
    old = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    if (
        not main.is_volume
        or main.body_count != 1
        or main.euler_number != old.euler_number
    ):
        raise ValueError("Envelope changed topology")
    return Mesh(np.asarray(main.vertices), np.asarray(main.faces))


def compare(old, new, views):
    from ..fusion.clay import gaps

    drift = []
    coverage = []
    for view in views:
        a, b = [np.isfinite(m.render(view.name, len(view.mask))[0]) for m in (old, new)]
        drift.append(
            float(((b ^ view.mask).sum() - (a ^ view.mask).sum()) / view.mask.sum())
        )
        for hole in gaps(view.mask):
            coverage.append(float(b[hole].mean() - a[hole].mean()))
    return drift, coverage


def rebuild(mesh, views):
    from ..fusion.clay import measure, relight, select
    from .detail import refine_detail

    info = evidence(mesh, views)
    report = dict(**info, selected=0, trials=[])
    if info["residual"] < 0.003 or info["jumps"] < 0.005:
        report["reason"] = "Weak evidence of unresolved depth breaks"
        return mesh, report
    original = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    winner = mesh
    best = measure(mesh, views)
    report["before"] = best
    for iteration in range(1, 4):
        trial = dict(accepted=False)
        report["trials"].append(trial)
        try:
            raw = envelope(winner, views)
            v, refit = select(raw, views, polish=True)
            candidate = Mesh(v, raw.faces)
            trial["level"] = refit["selected"]
            candidate, first = refine_detail(
                candidate, views, measure(candidate, views)
            )
            candidate, second = relight(candidate, views, measure(candidate, views))
            candidate, last = refine_detail(candidate, views, measure(candidate, views))
            trial["passes"] = [first["selected"], second["accepted"], last["selected"]]
            v, checks = guard(candidate.vertices, candidate.vertices, candidate.faces)
            candidate = Mesh(v, candidate.faces)
            final = trimesh.Trimesh(v, candidate.faces, process=False)
            if not final.is_volume or final.euler_number != original.euler_number:
                raise ValueError("Invalid refitted envelope")
            ratio = float(final.volume / original.volume)
            after = measure(candidate, views)
            if not np.isfinite(after):
                raise ValueError("Nonfinite envelope score")
            drift, coverage = compare(mesh, candidate, views)
            ok = bool(
                after < best * 0.99
                and 0.96 <= ratio <= 1.04
                and max(drift) < 0.002
                and max(coverage, default=0) <= 0.02
            )
            trial.update(
                error=after,
                volume_ratio=ratio,
                mask_drift=drift,
                hole_drift=coverage,
                accepted=ok,
                surface=checks,
            )
            if not ok:
                break
            winner, best = candidate, after
            report["selected"] = iteration
        except (ValueError, np.linalg.LinAlgError) as exc:
            trial["reason"] = str(exc)[:180]
            break
    return winner, report
