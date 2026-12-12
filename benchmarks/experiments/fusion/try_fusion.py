"""Build and compare candidates from aligned RGBA views without a reference GLB."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from fusion_probe import fuse
from model_audit import N, names
from research_geometry import reconstruct
from research_maps import predict
from review_glb import review, review_files
from select_mesh import rank
from weighted_audit import weighted

from viewsculpt import Mesh, prepare


def choose(front, reports):
    viable = [m for m, r in reports.items() if r.get("watertight")]
    flat = float(np.mean(front.normal[front.mask, 2] > 0.95))
    best = min(viable, key=lambda m: reports[m]["loss"]) if viable else None
    # Reuse the flatness test in volume.estimate, whose special relief solver
    # preserves recesses that may have very little impact on whole-view loss.
    preserve = flat > 0.48 and "legacy" in viable
    return dict(
        selected="legacy" if preserve else best,
        lowest_loss=best,
        flat_fraction=flat,
        preserve_relief=preserve,
    )


def trial(paths, folder, model, extended=False):
    views = prepare(paths, N, aligned=True)
    for v in views:
        predict(v, model)
    reports = {}
    folder.mkdir(exist_ok=True, parents=True)
    methods = ["legacy", "direct", "guard", "support"]
    if extended:
        methods += ["weighted-support", "weighted-direct"]
    for method in methods:
        path = folder / f"{method}.glb"
        try:
            if method == "legacy":
                mesh = reconstruct(views, size=N, model=None, aligned=True).mesh
            elif method.startswith("weighted-"):
                mesh = weighted(views, method.split("-")[1], observed_only=True)
            else:
                mesh = fuse(views, method)
            mesh.save(path)
            obj = Mesh.load(path)
            quality = review(obj, views)
            stats = rank(views, obj)
            if not np.isfinite(list(stats.values())).all():
                raise ValueError("Invalid fit score")
            reports[method] = dict(**stats, **quality)
        except ValueError as e:
            reports[method] = dict(error=str(e))
    result = dict(
        **choose(next(v for v in views if v.name == "front"), reports),
        size=N,
        inputs={k: str(v) for k, v in paths.items()},
        candidates=reports,
    )
    valid_paths = [folder / f"{m}.glb" for m, r in reports.items() if "error" not in r]
    if valid_paths:
        review_files(valid_paths, views, folder)
    selected = result["selected"]
    result["review_required"] = selected is None or bool(reports[selected]["warnings"])
    (folder / "ranking.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    if result["selected"] is None:
        raise ValueError("No watertight candidate. See ranking.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in names:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=os.environ.get("VIEWSCULPT_MODEL"))
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Include experimental weighted candidates",
    )
    args = parser.parse_args()
    if not args.model:
        parser.error("Set VIEWSCULPT_MODEL or pass --model")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output folder")
    print(
        json.dumps(
            trial(
                {k: getattr(args, k) for k in names},
                args.output,
                args.model,
                args.extended,
            ),
            indent=2,
        )
    )
