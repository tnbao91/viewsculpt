"""Choose a guarded five-view surface from image evidence before painting."""

import numpy as np
import trimesh
from scipy import ndimage as nd

from ..geometry.contour import errors, project
from ..mesh import Mesh
from .support import construct_support


def topology(v, f):
    m = trimesh.Trimesh(v, f, process=False)
    if not m.is_volume:
        raise ValueError("Expected closed oriented surface")
    count = int(m.body_count)
    return count, count - int(m.euler_number) // 2


def construct(views, size, report):
    opts = {}
    v, f = construct_support(views, size, opts, coverage=True)
    parts, handles = topology(v, f)
    use = True
    if handles or parts > 1:
        # A deficit on a grazing ray can create a spurious handle by
        # bridging adjacent limbs. Compare with unexpanded fusion.
        raw = {}
        a, b = construct_support(views, size, raw, stable=True)
        count, loops = topology(a, b)
        if handles > loops or parts > count:
            v, f, opts, use = a, b, raw, False
    if topology(v, f)[0] == 2 and all(
        nd.label(q.mask, np.ones((3, 3)))[1] == 1 for q in views
    ):
        for method in ("bridge", "local"):
            try:
                info = {}
                if method == "bridge":
                    a, b = construct_support(views, size, bridge=info, stable=True)
                else:
                    a, b = construct_support(views, size, info, coverage="local")
                if topology(a, b) == (1, topology(v, f)[1]):
                    v, f, opts, use = a, b, info, method
                    break
            except ValueError:
                continue
    report.update(opts, coverage=use)
    return v, f


def quality(candidate):
    v, f, history, _ = candidate
    parts, handles = topology(v, f)
    best = min(history, key=lambda h: h["cost"])
    return dict(
        cost=best["cost"],
        iou=float(np.mean(list(best["iou"].values()))),
        parts=parts,
        handles=handles,
    )


def contradicts(views, size, candidates):
    """Reject a cavity collapse if one camera loses both shape and shading agreement."""
    meshes = [Mesh(v * 2 / size, f) for v, f, _, _ in candidates.values()]
    for view in views:
        frames = [m.render(view.name, size) for m in meshes]
        inside = nd.binary_erosion(
            view.mask & np.isfinite(frames[0][0]) & np.isfinite(frames[1][0]),
            iterations=4,
        )
        if inside.sum() < 64:
            continue
        angles = []
        residuals = []
        for z, n in frames:
            angles.append(
                np.mean(
                    np.arccos(np.clip((n[inside] * view.normal[inside]).sum(1), -1, 1))
                )
            )
            delta = z[inside] - view.depth[inside]
            residuals.append(np.median(abs(delta - np.median(delta))))
        if angles[1] > max(angles[0] * 1.4, angles[0] + 0.045) and residuals[1] > max(
            1.5 * residuals[0], residuals[0] + 0.5
        ):
            return view.name
    return None


def baseline(views, size, build, *, textured=False):
    candidates = {}
    scores = {}
    for mode in ("standard", "joint"):
        try:
            result = build(mode)
            scores[mode] = quality(result)
            candidates[mode] = result
        except (ValueError, np.linalg.LinAlgError) as exc:
            scores[mode] = dict(reason=str(exc)[:160])
    if not candidates:
        raise ValueError(f"No valid five-view surface: {scores}")
    key = next(iter(candidates))
    veto = None
    if len(candidates) == 2:
        a, b = scores["standard"], scores["joint"]
        if (
            b["cost"] < a["cost"] * 0.98
            and b["iou"] >= a["iou"] - 0.002
            and b["parts"] <= a["parts"]
        ):
            key = "joint"
            veto = contradicts(views, size, candidates)
            if veto is not None:
                key = "standard"
    # Projected overlap can conceal disconnected surfaces. Require
    # connected evidence in every projection and preserve the hole count.
    if (
        key == "standard"
        and "joint" in candidates
        and scores["standard"]["parts"] >= 3
        and scores["joint"]["parts"] == 1
        and scores["joint"]["handles"] == scores["standard"]["handles"]
        and scores["joint"]["iou"] >= scores["standard"]["iou"] - 0.012
        and scores["joint"]["cost"] <= 1.25 * scores["standard"]["cost"]
        and all(nd.label(q.mask, np.ones((3, 3)))[1] == 1 for q in views)
    ):
        if textured and contradicts(views, size, candidates) is None:
            key = "joint"
    result = finish(views, size, candidates, scores, key, veto)
    current = result[3]["multiview"]
    if (
        key == "standard"
        and veto is None
        and "joint" in candidates
        and current["parts"] > 1
        and scores["joint"]["parts"] == 1
        and scores["joint"]["cost"] <= 1.15 * scores[key]["cost"]
        and scores["joint"]["iou"] >= scores[key]["iou"] - 0.025
        and all(nd.label(q.mask, np.ones((3, 3)))[1] == 1 for q in views)
    ):
        # Compare actual final projections. The initial IoU can penalize
        # a connected candidate for recoverable contour errors.
        if contradicts(views, size, candidates) is None:
            alt = finish(views, size, candidates, scores, "joint", None)
            v, f, history, extra = alt
            report = extra["multiview"]
            target = current["mask_errors"]
            report["disconnected_mask_errors"] = target
            obj = Mesh(v * 2 / size, f)
            for step in range(5):
                if all(x <= y for x, y in zip(report["mask_errors"], target)):
                    report["rescue_passes"] = step
                    return obj.vertices * (size / 2), f, history, extra
                if step == 4:
                    break
                try:
                    trial = project(obj, views, steps=4, passes=6)
                except ValueError:
                    break
                counts = [int(x.sum()) for x in errors(trial, views)]
                if sum(counts) >= sum(report["mask_errors"]):
                    break
                obj = trial
                report["mask_errors"] = counts
            current["rejected_connected_errors"] = report["mask_errors"]
    return result


def finish(views, size, candidates, scores, key, veto):
    v, f, history, extra = candidates[key]
    extra.pop("fusion", None)
    report = dict(selected=key, candidates=scores, conflicting_view=veto)
    extra["multiview"] = report
    base = Mesh(v * (2 / size), f)
    if scores[key]["parts"] > 1:
        from .clay import dominant

        try:
            base, report["cleanup"] = dominant(base, views)
        except ValueError:
            pass
    before = errors(base, views)
    report["initial_mask_errors"] = [int(x.sum()) for x in before]
    selected = base
    if any(x.any() for x in before):
        try:
            trial = project(base, views, steps=3, passes=7)
            after = errors(trial, views)
            if all(y.sum() <= x.sum() for x, y in zip(before, after)) and sum(
                y.sum() for y in after
            ) < sum(x.sum() for x in before):
                selected = trial
        except ValueError as exc:
            report["projection_error"] = str(exc)[:160]
    if key == "joint":
        from ..geometry.hanging import trim

        try:
            selected, report["branches"] = trim(selected, views)
        except ValueError as exc:
            report["branches"] = dict(accepted=False, reason=str(exc)[:160])
    report["mask_errors"] = [int(x.sum()) for x in errors(selected, views)]
    report["parts"], report["handles"] = topology(selected.vertices, selected.faces)
    return selected.vertices * (size / 2), selected.faces, history, extra


def previous(views, size, build, *, steps=4, detail=1.0, textured=False):
    result = baseline(views, size, build, textured=textured)
    report = result[3]["multiview"]
    target = report["mask_errors"]
    fragmented = report["parts"] > 1 and all(
        nd.label(q.mask, np.ones((3, 3)))[1] == 1 for q in views
    )
    if not fragmented and sum(target) < 1.5 * size:
        return result
    from ..geometry.legtrace import detect
    from ..mesh.surface import guard
    from ..refinement.refine import refine

    plan = detect(views, fragmented=fragmented)
    if plan is None:
        return result
    info = plan[2]
    report["trace"] = info
    info["fragmented"] = fragmented
    info["accepted"] = False
    try:
        v, f = construct_support(views, size, coverage=True, trace=plan)
        parts, handles = topology(v, f)
        if parts != 1 or (
            handles != report["handles"] and not (fragmented and handles == 0)
        ):
            info["reason"] = "topology"
            return result
        pos, history = refine(v, f, views, steps, detail)
        pos, surface = guard(v * 2 / size, pos * 2 / size, f)
        trial = project(Mesh(pos, f), views, steps=4, passes=6)
        counts = [int(a.sum()) for a in errors(trial, views)]
        if fragmented:
            for _ in range(3):
                if sum(counts) <= 0.75 * sum(target) and all(
                    a <= b for a, b in zip(counts, target)
                ):
                    break
                if sum(counts) > 3 * sum(target):
                    break
                nxt = project(trial, views, steps=4, passes=6)
                score = [int(a.sum()) for a in errors(nxt, views)]
                if sum(score) >= sum(counts):
                    break
                trial, counts = nxt, score
        info.update(before=target, after=counts)
        if sum(counts) > 0.75 * sum(target) or any(
            a > b for a, b in zip(counts, target)
        ):
            info["reason"] = "silhouette"
            return result
        if min(h["cost"] for h in history) > 1.1 * min(h["cost"] for h in result[2]):
            info["reason"] = "observations"
            return result
        info["accepted"] = True
        report.update(
            previous=report["selected"],
            selected="trace",
            mask_errors=counts,
            parts=parts,
            handles=handles,
        )
        return (
            trial.vertices * (size / 2),
            trial.faces,
            history,
            dict(multiview=report, surface=surface, coverage=True),
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        info["reason"] = str(exc)[:160]
        return result


def paired(views, size, build, *, steps=4, detail=1.0, textured=False):
    from ..mesh.surface import guard
    from ..refinement.refine import refine
    from .correspondence import agreement, improves, plan

    result = previous(views, size, build, steps=steps, detail=detail, textured=textured)
    report = result[3]["multiview"]
    target = report["mask_errors"]
    if report["selected"] == "trace" or not sum(target):
        return result
    proposal = plan(views)
    if proposal is None:
        return result
    info = proposal[-1]
    info.update(accepted=False, before=target)
    report["contacts"] = info
    try:
        v, f = construct_support(views, size, coverage=True, contacts=proposal)
        if topology(v, f) != (1, 0):
            info["reason"] = "topology"
            return result
        pos, history = refine(v, f, views, steps, detail)
        pos, surface = guard(v * 2 / size, pos * 2 / size, f)
        trial = Mesh(pos, f)
        for i in range(4):
            trial = project(trial, views, steps=4, passes=6)
            counts = [int(x.sum()) for x in errors(trial, views)]
            info.update(after=counts, passes=i + 1)
            if sum(counts) > 3 * sum(target):
                break
            if (
                i >= 1
                and sum(counts) <= 0.85 * sum(target)
                and all(a <= b for a, b in zip(counts, target))
            ):
                break
        if sum(counts) > 0.85 * sum(target) or any(
            a > b for a, b in zip(counts, target)
        ):
            info["reason"] = "silhouette"
            return result
        a = agreement(Mesh(result[0] * 2 / size, result[1]), views)
        b = agreement(trial, views)
        info.update(original=a, proposal=b)
        if not improves(a, b):
            info["reason"] = "observations"
            return result
        info["accepted"] = True
        report.update(
            previous=report["selected"],
            selected="contacts",
            mask_errors=counts,
            parts=1,
            handles=0,
        )
        return (
            trial.vertices * (size / 2),
            f,
            history,
            dict(multiview=report, surface=surface, coverage=True),
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        info["reason"] = str(exc)[:160]
        return result


def choose(views, size, build, *, steps=4, detail=1.0, textured=False):
    result = paired(views, size, build, steps=steps, detail=detail, textured=textured)
    result = consider_occlusion(views, size, consider_axes(views, size, result))
    from ..geometry.revolution import consider

    return consider(views, size, consider_profile(views, size, result))


def consider_profile(views, size, result):
    report = result[3]["multiview"]
    if report["selected"] in ("axes", "occluded") or report.get("handles"):
        return result
    return consider_axes(views, size, result, occluded=True, photometric=True)


def consider_occlusion(views, size, result):
    report = result[3]["multiview"]
    if report["selected"] == "axes" or report.get("handles", 0) > 1:
        return result
    return consider_axes(views, size, result, occluded=True)


def consider_axes(views, size, result, *, occluded=False, photometric=False):
    from ..geometry.axes import fit
    from ..mesh.surface import guard
    from .correspondence import agreement, improves

    report = result[3]["multiview"]
    target = report["mask_errors"]
    handles = report.get("handles", 0)
    if not occluded and (not sum(target) or handles):
        return result
    info = dict(accepted=False, before=target)
    if occluded and report.get("axes", {}).get("reason") == "Weak image support":
        info["retry"] = True
    try:
        method = "crossfit" if photometric else ("occluded" if occluded else "axes")
        trial = fit(
            views,
            info,
            occluded=occluded,
            aperture=bool(handles),
            photometric=photometric,
        )
        report[method] = info
        if topology(trial.vertices, trial.faces) != (1, handles):
            raise ValueError("Multiple components or handles")
        for i in range(3):
            trial = project(trial, views, steps=4, passes=6)
            counts = [int(a.sum()) for a in errors(trial, views)]
            info.update(after=counts, passes=i + 1)
            if i == 0 and sum(counts) > max(5 * sum(target), size * 4):
                raise ValueError("Large mask displacement")
            if i >= 1 and all(x <= y for x, y in zip(counts, target)):
                break
        for current, old, view in zip(counts, target, views):
            if current > old + 0.0025 * view.mask.sum():
                raise ValueError("Silhouette mismatch")
        if sum(counts) > sum(target) + 0.001 * sum(v.mask.sum() for v in views):
            raise ValueError("Aggregate silhouette mismatch")
        original = agreement(Mesh(result[0] * 2 / size, result[1]), views)
        proposal = agreement(trial, views)
        info.update(original=original, proposal=proposal)
        # For overlapping supports the inferred relative depth may prefer a
        # single solid. Require stronger photometric and normal evidence here.
        strong = (
            occluded
            and proposal["normal"] < 0.8 * original["normal"]
            and proposal["shading"] < 0.6 * original["shading"]
            and (
                proposal["depth"] <= 1.5 * original["depth"]
                or (
                    "seams" in info
                    and sum(counts) <= size * 0.12
                    and proposal["depth"] < 0.09 * size
                )
            )
        )
        if photometric:
            # Test projection and absolute normal agreement separately from
            # intensity. Patterned albedo violates the global clay light model.
            local_gain = np.mean(np.abs(info["score_gaps"]))
            strong = (
                local_gain > 0.12
                and proposal["normal"] < min(0.30, 1.15 * original["normal"])
                and sum(counts) <= size * 0.15
                and proposal["depth"] < 0.09 * size
                and (
                    proposal["shading"] < 0.8 * original["shading"]
                    or (
                        local_gain > 0.25
                        and sum(counts) == 0
                        and proposal["shading"] < 1.5 * original["shading"]
                    )
                )
            )
            if not strong:
                raise ValueError("Insufficient independent surface evidence")
        elif (not strong and not improves(original, proposal)) or (
            proposal["shading"] > 0.85 * original["shading"]
        ):
            raise ValueError("Weak image support")
        pos, surface = guard(trial.vertices, trial.vertices, trial.faces)
        info["accepted"] = True
        report.update(
            previous=report["selected"],
            selected=method,
            mask_errors=counts,
            parts=1,
            handles=handles,
        )
        return (
            pos * (size / 2),
            trial.faces,
            [],
            dict(multiview=report, surface=surface),
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        info["reason"] = str(exc)[:160]
        return result
