"""Experimental CPU refinement of a registered, untextured clay GLB."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from micro_surface import divide, mark, solve
from paint_guard import inspect
from review_glb import review, review_files

from viewsculpt import Mesh, prepare
from viewsculpt.images import ROT


def refine_candidate(base, views):
    checks = inspect(base, views)
    reasons = {k: v["reason"] for k, v in checks.items() if v["reason"]}
    log = dict(views=checks, applied=False, initial_triangles=len(base.faces))
    if any(v != "insufficient shading" for v in reasons.values()):
        log["skipped"] = reasons
        return base, log
    usable = [v for v in views if v.name not in reasons]
    if not usable:
        log["skipped"] = reasons
        return base, log
    marked = mark(base, usable)
    log.update(marked_vertices=int(marked.sum()), used=[v.name for v in usable])
    if not marked.any():
        log["skipped"] = "no fine detail found"
        return base, log
    fine = divide(base, marked)
    result = solve(fine, usable, steps=4, bending=1750, directional=True)
    before, after = review(base, views), review(result, views)
    worsened = [
        k
        for k in before["views"]
        if before["views"][k]["iou"] - after["views"][k]["iou"] > 0.01
    ]
    log.update(before=before, after=after)
    if (
        worsened
        or set(after["warnings"]) - set(before["warnings"])
        or after["euler"] != before["euler"]
        or after["components"] != before["components"]
        or not np.isfinite(result.vertices).all()
    ):
        log["skipped"] = "mask or topology regression"
        return base, log
    log.update(applied=True, triangles=len(result.faces))
    return result, log


def run(source, paths, folder, size):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Choose an empty output folder")
    scene = trimesh.load(source, force="scene", process=False)
    if len(scene.geometry) != 1 or len(scene.graph.nodes_geometry) != 1:
        raise ValueError("Expected a single untextured mesh")
    mesh = next(iter(scene.geometry.values()))
    if mesh.visual.kind is not None:
        raise ValueError(
            "Use an unpainted clay GLB. This prototype does not transfer materials."
        )
    base = Mesh.load(source)
    views = prepare(paths, size, aligned=True)
    candidate, log = refine_candidate(base, views)
    folder.mkdir(exist_ok=True, parents=True)
    outputs = [source]
    if log["applied"]:
        path = folder / "candidate.glb"
        candidate.save(path)
        outputs.append(path)
    review_files(outputs, views, folder)
    (folder / "decision.json").write_text(json.dumps(log, indent=2, allow_nan=False))
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=384, choices=[192, 256, 320, 384, 512])
    for k in ROT:
        p.add_argument("--" + k, type=Path, required=k == "front")
    args = p.parse_args()
    try:
        result = run(
            args.source,
            {k: getattr(args, k) for k in ROT if getattr(args, k)},
            args.output,
            args.size,
        )
        print("Review candidate.glb" if result["applied"] else result["skipped"])
    except (ValueError, OSError) as exc:
        p.error(str(exc))
