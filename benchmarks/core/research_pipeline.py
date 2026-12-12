"""Four-view reconstruction with optional top-view validation."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from research_providers import BACKENDS, geometry

from viewsculpt.evaluation.diagnostics import surface_checks
from viewsculpt.inputs.images import ROT, load
from viewsculpt.mesh import Mesh
from viewsculpt.refinement.silhouette import measure, observations, refine
from viewsculpt.rendering.metal import renderer
from viewsculpt.result import Result

SIDES = ("front", "left", "back", "right")


def generate(folder, model_dir, seed):
    root = (
        Path(
            model_dir
            or os.getenv("VIEWSCULPT_2MV_DIR")
            or Path(__file__).resolve().parents[2] / ".runtime/models/2mv"
        )
        .expanduser()
        .resolve()
    )
    python = root / "env/bin/python"
    for file in (
        python,
        root / "tencent/hy3dgen/__init__.py",
        root / "config.yaml",
        root / "model.fp16.safetensors",
    ):
        if not file.is_file():
            raise FileNotFoundError(
                f"Missing {file}. Run bash scripts/install_2mv.sh or set VIEWSCULPT_2MV_DIR"
            )
    subprocess.run(
        [
            python,
            "-I",
            Path(__file__).with_name("research_worker.py"),
            root,
            folder,
            str(seed),
        ],
        check=True,
        stdout=sys.stderr,
        env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0"},
    )
    return Mesh.load(folder / "raw.glb"), json.loads(
        (folder / "stats.json").read_text()
    )


def align(raw, masks):
    """Fit a single scale and translation from four side silhouettes only."""
    centers, widths = [], []
    for name in SIDES:
        mask = masks[name]
        n = len(mask)
        y, x = np.where(mask)
        bounds = np.array([[x.min(), x.max()], [y.min(), y.max()]])
        centers.append(((bounds.sum(axis=1) + 1 - n) * [1, -1] / n) @ ROT[name][:2])
        widths.append(((bounds[:, 1] - bounds[:, 0] + 1) * 2 / n) @ abs(ROT[name][:2]))
    middle = np.sum(centers, axis=0) / [2, 4, 2]
    size = np.sum(widths, axis=0) / [2, 4, 2]
    v = raw.vertices
    if (
        not len(raw.faces)
        or not len(v)
        or not np.isfinite(v).all()
        or not np.ptp(v, axis=0).any()
    ):
        raise ValueError("Invalid generated mesh")
    extent = np.ptp(v, axis=0)
    factor = float((extent @ size) / (extent @ extent))
    mesh = Mesh((v - (v.max(axis=0) + v.min(axis=0)) / 2) * factor + middle, raw.faces)
    return mesh, dict(scale=factor, center=middle.tolist())


def reconstruct(
    images,
    *,
    masks=None,
    model_dir=None,
    backend="2mv",
    seed=42,
    attempts=3,
    refine_steps=5,
    target_mean=0.97,
    target_min=0.95,
    fit_top=False,
    depths=None,
    report_only=False,
):
    """Set report_only=True to measure one aligned mesh without editing or retrying."""
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Choose from {BACKENDS}")
    if backend != "2mv" and model_dir is not None:
        raise ValueError("model_dir only applies to 2mv")
    if not isinstance(report_only, bool):
        raise ValueError("report_only must be a boolean")
    if not all(type(x) is int for x in (attempts, seed, refine_steps)) or not (
        1 <= attempts <= 3 and 0 <= refine_steps <= 12 and 0 <= seed <= 2**63 - 3
    ):
        raise ValueError(
            "Expected 1–3 attempts, 0–12 refinement steps and a nonnegative 63-bit seed"
        )
    if not 0 <= target_min <= target_mean <= 1:
        raise ValueError("Expected 0 <= target_min <= target_mean <= 1")
    if (
        not isinstance(images, dict)
        or not set(SIDES) <= images.keys()
        or images.keys() - set(SIDES) - {"top"}
    ):
        raise ValueError("Provide front, left, back and right, optionally top")
    masks = masks or {}
    if set(masks) - images.keys():
        raise ValueError("Mask without matching image")
    if fit_top and "top" not in images:
        raise ValueError("fit_top requires the top image")
    depths = depths or {}
    if set(depths) - images.keys():
        raise ValueError("Depth without matching image")
    silhouettes = {}
    colors = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, image in images.items():
            rgb, mask, _ = load(image, masks.get(name))
            n = len(mask)
            if (
                mask.shape != (n, n)
                or not 16 <= n <= 2048
                or (silhouettes and n != len(next(iter(silhouettes.values()))))
            ):
                raise ValueError(
                    "Use aligned square views of equal size (16 to 2048 px)"
                )
            if name in depths and (
                not isinstance(depths[name], np.ndarray)
                or depths[name].shape != mask.shape
                or depths[name].dtype.kind not in "iuf"
            ):
                raise ValueError(
                    "Depth must be a numeric array in pixel units matching its view"
                )
            silhouettes[name] = mask
            colors[name] = rgb
            if backend == "2mv" and name in SIDES:
                Image.fromarray(np.dstack((rgb, mask.astype("uint8") * 255))).save(
                    folder / f"{name}.png"
                )

        def produce(index):
            if backend != "2mv":
                return geometry(
                    backend, folder, silhouettes, fit_top and not report_only
                )
            # A failed retry must never reuse files from the previous worker.
            path = folder / str(index)
            path.mkdir()
            for name in SIDES:
                os.link(folder / f"{name}.png", path / f"{name}.png")
            return generate(path, model_dir, seed + index)

        # Check the installation and complete the first inference before starting Metal.
        initial = produce(0)
        with renderer(n) as render:
            return select_mesh(
                lambda index: produce(index) if index else initial,
                render,
                silhouettes,
                colors,
                depths,
                seed,
                attempts,
                refine_steps,
                target_mean,
                target_min,
                fit_top,
                report_only=report_only,
                backend=backend,
            )


def select_mesh(
    produce,
    render,
    masks,
    colors,
    depths,
    seed,
    attempts,
    steps,
    target_mean,
    target_min,
    fit_top,
    *,
    report_only=False,
    backend="2mv",
):
    fitting = {k: masks[k] for k in SIDES}
    if fit_top:
        fitting["top"] = masks["top"]
    records = []
    best = None
    n = len(masks["front"])
    ai = backend == "2mv"
    if not ai:
        attempts = 1
    stop = "attempt_limit" if ai else "deterministic_backend"
    for index in range(attempts):
        try:
            raw, stats = produce(index)
            candidate, alignment = align(raw, masks)
        except (subprocess.CalledProcessError, OSError, ValueError) as exc:
            if best is None:
                raise
            records.append(dict(seed=seed + index, error=str(exc)))
            stop = "worker_failed"
            break
        if index == 0:
            original = candidate
        if report_only:
            mesh = candidate
            quality, _ = measure(mesh, fitting, render)
            history = [dict(**quality, accepted=True)]
        else:
            mesh, quality, history = refine(
                candidate,
                fitting,
                render,
                steps,
                target_mean=target_mean,
                target_min=target_min,
            )
        passed = quality["mean_iou"] >= target_mean and quality["min_iou"] >= target_min
        record = dict(
            seed=seed + index if ai else None,
            passed=passed,
            quality=quality,
            history=history,
            inference=stats,
            alignment=alignment,
        )
        records.append(record)
        rank = (passed, quality["score"])
        if best is None or rank > best[0]:
            best = (rank, mesh, record)
        if report_only:
            stop = "report_only"
            break
        if passed:
            stop = "target_reached"
            break
    _, mesh, selected = best
    checks = {}
    for name, mask in masks.items():
        z, normal = render(mesh, name)
        metrics, _ = observations(name, mask, z)
        checks[name] = {
            **metrics,
            **surface_checks(colors[name], mask, z, normal, depths.get(name)),
        }
    return Result(
        mesh,
        dict(
            backend=backend,
            model={
                "2mv": "Hunyuan3D-2mv",
                "sculta": "Sculta",
                "img2threejs": "img2threejs visual hull",
            }[backend],
            report_only=report_only,
            device="MPS + MLX" if ai else "CPU geometry",
            renderer="Metal",
            views=list(SIDES) if ai or report_only else list(fitting),
            size=n,
            fit_views=list(fitting),
            validation_views=sorted(set(masks) - set(fitting)),
            alignment=selected["alignment"],
            silhouette_iou={k: m["iou"] for k, m in checks.items()},
            vertices=len(mesh.vertices),
            triangles=len(mesh.faces),
            inference=selected["inference"],
            diagnostics=checks,
            attempts=records,
            selected_seed=selected["seed"],
            target=dict(mean_iou=target_mean, min_iou=target_min),
            silhouette_passed=selected["passed"],
            stop_reason=stop,
        ),
        original=None if report_only else original,
    )
