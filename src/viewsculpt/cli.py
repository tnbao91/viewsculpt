import argparse
import json
from pathlib import Path

from . import reconstruct
from .evaluation.metrics import score
from .inputs.images import ROT
from .mesh import Mesh


def main(argv=None):
    p = argparse.ArgumentParser(prog="viewsculpt")
    sub = p.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build", help="Reconstruct an isolated object")
    build.add_argument("front")
    for k in ROT:
        if k != "front":
            build.add_argument("--" + k)
        build.add_argument("--" + k + "-mask")
    build.add_argument("-o", "--output", type=Path, required=True)
    build.add_argument(
        "--subpixel",
        action="store_true",
        help="Recover bilinear shifts of opaque RGBA cutouts before thresholding. Implies --auto-align.",
    )
    build.add_argument(
        "--cavity-fraction",
        type=float,
        help="Known depth divided by height for an unresolved cylindrical opening in clay mode.",
    )
    build.add_argument(
        "--shadow-lights",
        nargs=3,
        metavar=("VIEW", "DX", "DY"),
        help="Use opposing calibrated shadows. Slopes toward red light in pixels per depth pixel, right/down positive. Blue uses the opposite slope.",
    )
    build.add_argument(
        "--shadow-opposite",
        help="Second exposure at opposite slope instead of encoded red and blue channels.",
    )
    build.add_argument("--aligned", action="store_true")
    build.add_argument(
        "--auto-align",
        action="store_true",
        help="Correct small pixel translations before prediction. Requires five or six square orthographic views at a common scale. Implies --aligned.",
    )
    build.add_argument(
        "--unlit",
        action="store_true",
        help="Include color and display opaque sRGB image colors without scene lighting in GLB.",
    )
    build.add_argument(
        "--flat",
        action="store_true",
        help="Split vertices per triangle for hard-surface shading on export.",
    )
    build.add_argument(
        "--section-alternatives",
        type=Path,
        metavar="DIRECTORY",
        help="Export uncolored one-to-one alternatives for unresolved rectangular upright parts.",
    )
    build.add_argument(
        "--estimate-albedo",
        action="store_true",
        help="Estimate diffuse color under shared camera-relative lighting. Implies --color.",
    )
    build.add_argument("--color", action="store_true")
    build.add_argument(
        "--separate-paint",
        action="store_true",
        help="Estimate relative reflectance for small solid-color marks before clay geometry inference. Preserve original RGB for vertex colors.",
    )
    build.add_argument(
        "--relative-color",
        action="store_true",
        help="Use estimated relative colors at base level 180. Includes --color and --separate-paint. Falls back to original colors when uncertain.",
    )
    build.add_argument("--size", type=int, default=256)
    build.add_argument("--steps", type=int, default=4)
    build.add_argument("--tiles", type=int, default=1)
    build.add_argument("--thickness", type=float, default=1)
    build.add_argument("--detail", type=float, default=1)
    build.add_argument("--carve", type=float, default=1)
    build.add_argument(
        "--check-surface",
        action="store_true",
        help="Check float32 face intersections and reduce local folds (requires viewsculpt[surface])",
    )
    build.add_argument(
        "--fusion",
        choices=("standard", "classic", "support", "clay", "sweep"),
        default="standard",
        help="Standard compares guarded surfaces with five aligned predictions and viewsculpt[surface]. Classic keeps the original volume workflow. Sweep fits loops with optional narrow gaps on CPU from five aligned views and needs viewsculpt[surface]. Support and clay require five aligned predictions. Clay also needs uniform material, shared lighting and viewsculpt[surface]",
    )
    group = build.add_mutually_exclusive_group()
    group.add_argument("--model", default="auto")
    group.add_argument("--cpu", action="store_true")
    check = sub.add_parser(
        "compare", help="Measure two GLB files in a shared coordinate frame"
    )
    check.add_argument("reference")
    check.add_argument("candidate")
    check.add_argument("--size", type=int, default=256)
    check.add_argument("--angles", nargs="+", default=["front", "left", "back", "37"])
    a = p.parse_args(argv)
    if a.action == "compare":
        ref, cand = Mesh.load(a.reference), Mesh.load(a.candidate)
        result = {}
        for name in a.angles:
            angle = name if name in ROT else float(name)
            result[name] = score(ref.render(angle, a.size), cand.render(angle, a.size))
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    images = {k: getattr(a, k) for k in ROT if getattr(a, k)}
    masks = {k: getattr(a, k + "_mask") for k in ROT if getattr(a, k + "_mask")}
    if set(masks) - set(images):
        p.error("Mask without matching image")
    try:
        r = reconstruct(
            images,
            size=a.size,
            masks=masks,
            aligned=a.aligned,
            auto_align=a.auto_align,
            subpixel=a.subpixel,
            model=None if a.cpu else a.model,
            tiles=a.tiles,
            steps=a.steps,
            detail=a.detail,
            thickness=a.thickness,
            carve=a.carve,
            estimate_albedo=a.estimate_albedo,
            color=a.color or a.unlit,
            separate_paint=a.separate_paint,
            relative_color=a.relative_color,
            check_surface=a.check_surface,
            fusion=a.fusion,
            cavity_fraction=a.cavity_fraction,
            shadow_lights=(
                a.shadow_lights[0],
                float(a.shadow_lights[1]),
                float(a.shadow_lights[2]),
            )
            if a.shadow_lights
            else None,
            shadow_opposite=a.shadow_opposite,
        )
        if a.section_alternatives is not None and r.report.get("sections", {}).get(
            "alternatives"
        ):
            a.section_alternatives.mkdir(parents=True, exist_ok=False)
            for i, mesh in enumerate(r.section_alternatives(), 1):
                mesh.save(a.section_alternatives / f"option-{i:03}.glb", flat=a.flat)
        r.save(a.output, unlit=a.unlit, flat=a.flat)
        print(json.dumps(r.report, indent=2))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
