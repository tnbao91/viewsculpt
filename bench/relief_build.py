"""Optional refinement of paired relief on a convex support. No semantic labels."""

import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from body_build import verify
from edge_select import loss
from lamp import lights
from paint_guard import inspect
from relief_detect import propose
from relief_extra import extra
from relief_patch import compose
from relief_polish import optimize, polish
from relief_seam import settle
from relief_shell import contours, distance, fit, photo_fit, seed
from review_glb import compare_masks
from scipy import ndimage as nd

from viewsculpt import Mesh


def pairs(candidates, initial=()):
    strong = [
        q
        for q, stats, _ in candidates
        if stats[-1] > 0.91 and stats[0] < 2.5 and stats[1] > 0.88
    ]
    for q in initial:
        if max(q[2:4]) < 12 and not any(
            np.linalg.norm(q[:2] - p[:2]) < 2 for p in strong
        ):
            strong.append(q)
    groups = []
    for p, q in combinations(strong, 2):
        dx = abs(p[0] - q[0])
        if not 3.1 < dx / np.mean([p[2], q[2]]) < 8:
            continue
        if abs(p[1] - q[1]) > 1.8 or abs(p[7] - q[7]) > 1.7:
            continue
        if np.max(abs(np.log(p[2:5] / q[2:5]))) > 0.22:
            continue
        center = (p + q) / 2
        nearby = [
            r
            for r in strong
            if abs(r[0] - center[0]) < 0.18 * dx
            and abs(r[1] - center[1]) < 0.65 * dx
            and r[7] > center[7] + 1
        ]
        groups.append(([p, q], sorted(nearby, key=lambda r: -r[7])))
    return sorted(groups, key=lambda group: -group[0][0][7])


def estimate(mesh, views, light, q, f):
    start = seed(q, f)
    p = fit(mesh, start, start[3] * 0.08)
    if p is None:
        raise ValueError("too few surface samples")
    return photo_fit(mesh, views, light, p)


def reconstruct_group(mesh, views, light, pair, near):
    center = np.mean(pair, axis=0)
    head = contours(views, estimate(mesh, views, light, center, 6))
    span = abs(pair[0][0] - pair[1][0])
    if not (
        span * 0.85 < head[3] < span * 2.25
        and min(head[3:]) > 16
        and max(head[3:]) < 68
        and abs(head[0] + 95.5 - center[0]) < span * 0.18
    ):
        raise ValueError("uncertain main surface")
    d = distance(mesh.vertices * 96, head)
    if np.mean(abs(d) < 1.9) < 0.1:
        raise ValueError("too little support")
    parts = pair.copy()
    supports = []
    if near:
        q = near[0]
        cap = estimate(mesh, views, light, q, 1.8)
        if (
            min(cap[3:]) < 3
            or max(cap[3:]) > 0.63 * head[3]
            or abs(cap[0] + 95.5 - q[0]) > q[2] * 0.7
            or abs(cap[2] + cap[5] - q[7]) > q[4] * 1.3
        ):
            raise ValueError("ambiguous inner support")
        supports.append(cap)
        parts.append(q)
    return head, parts, supports


def diagnose(mesh, views, light, head):
    v = views[0]
    z, p = mesh.render(v.name, 192)
    y, x = np.indices(z.shape)
    a, b, c, r, s, t = head
    h = 1 - ((x - 95.5 - a) / r) ** 2 - ((95.5 - y - b) / s) ** 2
    core = (h > 0.35) & np.isfinite(z) & v.mask
    pred = np.maximum(*[p @ g[:3] + g[3] for g in light["front"]])
    err = np.where(core, abs(pred - v.rgb.mean(2)), 0)
    labels, _ = nd.label(err > 14, np.ones((3, 3)))
    return int(np.bincount(labels.ravel())[1:].max(initial=0))


def process(path, views, folder, prior=None):
    folder.mkdir(parents=True, exist_ok=False)
    m = Mesh.load(path)
    record = {"source": verify(m, None), "attempts": []}

    def finish(status, result=path):
        record["status"] = status
        (folder / "decision.json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
        print("relief", status, flush=True)
        return result

    if any(x["reason"] for x in inspect(m, views).values()):
        return finish("skipped: shading")
    light = lights(m, views)
    candidates = list(propose(m, views, light))
    record["peaks"] = [q.tolist() for q, *_ in candidates]
    initial = []
    secondary = []
    if prior and prior.exists():
        previous = json.loads(prior.read_text())
        initial = np.array(previous["parts"])
        secondary = np.array(previous["secondary"])
    groups = pairs(candidates, initial)
    if not groups:
        return finish("skipped: no supported pair")
    before = loss(m, views, light)
    for pair, near in groups[:2]:
        data = {}
        record["attempts"].append(data)
        try:
            head, parts, supports = reconstruct_group(m, views, light, pair, near)
            if not supports:
                center = np.mean(pair, axis=0)
                span = abs(pair[0][0] - pair[1][0])
                for r in [*initial, *secondary]:
                    if (
                        abs(r[0] - center[0]) < span * 0.42
                        and abs(r[1] - center[1]) < span * 0.7
                        and r[7] > center[7] - 0.6
                    ):
                        parts.append(r)
            parts, supports = polish(views, light, head, parts, supports)
            layered = not supports and len(parts) > 2
            if layered:
                # Compact overlapping peaks can start several pixels too deep.
                # Refit them against their parents until the depth stabilizes.
                for i, q in enumerate(parts):
                    if max(q[2:4]) < 4:
                        for _ in range(4):
                            candidate = optimize(
                                q, [head, *parts[:i], *parts[i + 1 :]], views, light
                            )
                            if np.linalg.norm(candidate - q) < 0.01:
                                break
                            q = candidate
                        parts[i] = q
                small = extra(head, parts, views, light)
                if small is not None:
                    parts.append(small)
            data.update(
                shell=head.tolist(),
                parts=np.asarray(parts).tolist(),
                supports=np.asarray(supports).tolist(),
            )
            result = compose(
                m, head, parts, supports, margin=0.8, reach=0.6, clear=layered
            )
            if layered:
                result = settle(result, head, views)
            with TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp) / "relief.glb"
                result.save(output)
                new = Mesh.load(output)
                data["geometry"] = verify(new, record["source"]["euler"])
                after = loss(new, views, light)
                gain = before - after
                errors = diagnose(new, views, light, head)
                data.update(
                    gain=gain.tolist(),
                    percent=float(gain.sum() / before.sum()),
                    unexplained=errors,
                )
                if (
                    gain.sum() < 0.012 * before.sum()
                    or gain[0] <= 0
                    or (gain > 0).sum() < 3
                    or (after > 1.05 * before).any()
                ):
                    raise ValueError("image disagreement")
                if errors > 16:
                    raise ValueError("unexplained local contrast")
                for v in views:
                    a, b = [
                        compare_masks(v.mask, np.isfinite(obj.render(v.name, 192)[0]))
                        for obj in (m, new)
                    ]
                    if b["iou"] < a["iou"] - 0.002 or any(
                        g["filled_fraction"] > 0.5 for g in b["gaps"]
                    ):
                        raise ValueError("mask regression")
                final = folder / "relief.glb"
                output.rename(final)
            return finish("accepted", final)
        except ValueError as err:
            data["rejected"] = str(err)[:150]
    return finish("rejected")
