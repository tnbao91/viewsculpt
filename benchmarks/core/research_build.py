"""Historical refinement CLI used by benchmark tests."""

import argparse
import json
import subprocess
from pathlib import Path

from research_pipeline import SIDES, reconstruct
from research_providers import BACKENDS


def main(argv=None):
    p = argparse.ArgumentParser(prog="research_build", allow_abbrev=False)
    sub = p.add_subparsers(dest="action", required=True)
    build = sub.add_parser(
        "build",
        help="Build a GLB from local orthographic views",
        allow_abbrev=False,
    )
    build.add_argument("front")
    build.add_argument(
        "--backend",
        choices=BACKENDS,
        default="2mv",
        help="2mv (default), Sculta CSG or img2threejs visual hull",
    )
    for name in (*SIDES, "top"):
        if name != "front":
            build.add_argument(
                "--" + name,
                required=name != "top",
                help="Validation only unless --fit-top is set"
                if name == "top"
                else None,
            )
        build.add_argument("--" + name + "-mask")
    build.add_argument("--model-dir", type=Path, help="2mv installation directory")
    build.add_argument("-o", "--output", type=Path, required=True)
    build.add_argument(
        "--report-only",
        action="store_true",
        help="Measure one aligned mesh without editing vertices or regenerating",
    )
    build.add_argument("--seed", type=int, default=42)
    build.add_argument(
        "--attempts",
        type=int,
        default=3,
        help="Maximum 2mv generations (1–3), stopping early on success",
    )
    build.add_argument(
        "--refine-steps",
        type=int,
        default=5,
        help="Maximum local steps per mesh (0–12)",
    )
    build.add_argument("--target-mean", type=float, default=0.97)
    build.add_argument("--target-min", type=float, default=0.95)
    build.add_argument(
        "--fit-top",
        action="store_true",
        help="Use top in silhouette fitting and selection",
    )
    a = p.parse_args(argv)
    try:
        if a.output.suffix.lower() != ".glb":
            p.error("Output must be a .glb")
        images = {k: getattr(a, k) for k in (*SIDES, "top") if getattr(a, k)}
        masks = {
            k: getattr(a, k + "_mask")
            for k in (*SIDES, "top")
            if getattr(a, k + "_mask")
        }
        result = reconstruct(
            images,
            masks=masks,
            model_dir=a.model_dir,
            backend=a.backend,
            seed=a.seed,
            report_only=a.report_only,
            attempts=a.attempts,
            refine_steps=a.refine_steps,
            target_mean=a.target_mean,
            target_min=a.target_min,
            fit_top=a.fit_top,
        )
        result.save(a.output)
        report = result.report
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))
