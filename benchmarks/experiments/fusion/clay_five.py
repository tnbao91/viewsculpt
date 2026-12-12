"""Build one experimental solid character from five registered clay PNGs."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from body_build import verify
from inverse_refine import stages
from lamp import policy, select
from lod_repair import decimate, fix, validate
from model_audit import names
from paint_guard import inspect
from research_geometry import reconstruct
from review_glb import compare_masks, review_files
from transfer_clean import clean
from transfer_detail import enhance
from weighted_audit import weighted

from viewsculpt import Mesh, prepare


def run(
    folder,
    output,
    cpu=False,
    feet=False,
    auto_light=False,
    relief=False,
    ridges=False,
    warp=False,
    cavity=False,
    planes=False,
    nested=False,
    rim=False,
    check_surface=False,
):
    images = {k: folder / (k + ".png") for k in names}
    views = prepare(images, 192, aligned=True)
    big = prepare(images, 384, aligned=True)
    output.mkdir(parents=True, exist_ok=False)
    record = dict(mode="cpu" if cpu else "moge", images=list(images))
    if cpu:
        cpu_result = reconstruct(
            views, size=192, model=None, aligned=True, check_surface=check_surface
        )
        base = cpu_result.mesh
        if check_surface:
            record["surface"] = cpu_result.report["surface"]
    else:
        model = os.environ.get("VIEWSCULPT_MODEL")
        if not model:
            raise ValueError("Set VIEWSCULPT_MODEL or use --cpu")
        from under_predict import guarded

        record["retried"] = [v.name for v in views if guarded(v, model)]
        base = weighted(
            views, "support", surface_report=record if check_surface else None
        )
    start = output / "start.glb"
    base.save(start)
    obj, record["clean"] = clean(Mesh.load(start), views)
    expected = validate(obj)
    record["source_euler"] = expected
    screening = inspect(obj, big)
    if planes and any(s["reason"] for s in screening.values()):
        from plane_preflight import recover

        recovered, record["inset_trials"] = recover(
            obj, views, big, screening, expected
        )
        if recovered is not None:
            recovered.save(output / "inset.glb")
            obj = Mesh.load(output / "inset.glb")
            record["inset"] = verify(obj, expected)
            screening = inspect(obj, big)
    if any(s["reason"] for s in screening.values()):
        raise ValueError(screening)
    if auto_light:
        record["lighting"] = select(obj, views)
    light = record.get("lighting", {})
    with policy(light.get("separate", False), light.get("world_axis")):
        return finish(
            obj,
            views,
            big,
            images,
            output,
            record,
            expected,
            start,
            feet,
            relief,
            ridges,
            warp,
            cavity,
            planes,
            nested,
            rim,
        )


def finish(
    obj,
    views,
    big,
    images,
    output,
    record,
    expected,
    start,
    feet,
    relief,
    ridges,
    warp=False,
    cavity=False,
    planes=False,
    nested=False,
    rim=False,
):
    # Preserve the validated cut instead of remeshing its thin beveled rim.
    if "surface" in record and "inset" not in record:
        from organic_edge import anchored

        coarse, record["anchored"] = anchored(obj, big, expected)
    else:
        coarse = (
            obj
            if "inset" in record
            else next(stages(obj, big, pooled=True, grazing=True, edge_weight=550.0))
        )
    if len(coarse.faces) > 80000:
        coarse = fix(decimate(coarse, 80000))[0]
    edge = output / "edge.glb"
    coarse.save(edge)
    record["edge"] = verify(Mesh.load(edge), expected)
    detailed = enhance(edge, images, output / "features", adaptive=True)
    paths_to_check = [detailed, edge]
    if feet:
        from under_build import process

        paths_to_check.insert(0, process(detailed, views, output / "ground"))
    if relief:
        from relief_build import process as refine_relief

        path = refine_relief(
            paths_to_check[0],
            views,
            output / "relief",
            output / "features/parts/parts.json",
        )
        paths_to_check.insert(0, path)
    if ridges:
        from filter_build import process as recover

        paths_to_check.insert(
            0, recover(paths_to_check[0], views, output, output / "ridges", expected)
        )
    if warp:
        from warp_build import process as deform

        paths_to_check.insert(
            0,
            deform(
                paths_to_check[0],
                views,
                output,
                output / "warp",
                expected,
                curvature=True,
            ),
        )
    if planes:
        from plane_build import process as planes_stage

        paths_to_check.insert(
            0,
            planes_stage(
                paths_to_check[0],
                views,
                output / "planes",
                expected,
                allow_cut="inset" not in record,
            ),
        )
    if cavity:
        from warp_carve import process as carve

        paths_to_check.insert(
            0, carve(paths_to_check[0], views, output / "cavity", expected)
        )
    if planes and record["mode"] == "moge":
        from plane_select import alternative

        other = alternative(
            paths_to_check[0],
            views,
            images,
            output,
            record,
            expected,
            run,
            feet,
            relief,
            ridges,
            warp,
            cavity,
        )
        if other:
            paths_to_check.insert(0, other)
    if nested:
        from nested import process as nested_stage

        paths_to_check.insert(
            0, nested_stage(paths_to_check[0], views, output / "nested", expected)
        )
    if rim:
        from rim import process as rim_stage

        paths_to_check.insert(
            0, rim_stage(paths_to_check[0], views, output / "rim", expected)
        )
    options = []
    for path in dict.fromkeys(paths_to_check):
        obj = Mesh.load(path)
        stats = verify(obj, expected)
        masks = {
            v.name: compare_masks(v.mask, np.isfinite(obj.render(v.name, 192)[0]))
            for v in views
        }
        accepted = all(
            m["iou"] >= 0.94 and not any(h["filled_fraction"] > 0.5 for h in m["gaps"])
            for m in masks.values()
        )
        options.append(
            dict(
                path=str(path.relative_to(output)),
                accepted=accepted,
                stats=stats,
                masks=masks,
            )
        )
    record["options"] = options
    winner = next((r["path"] for r in options if r["accepted"]), None)
    record["chosen"] = winner
    (output / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    paths = [start, edge]
    if winner:
        final = output / "candidate.glb"
        final.write_bytes((output / winner).read_bytes())
        verify(Mesh.load(final), expected)
        paths.append(final)
    review_files(paths, views, output)
    if not winner:
        raise ValueError("Silhouette check failed")
    print(output, winner, flush=True)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--feet", action="store_true", help="Try paired ground-contact refinement"
    )
    parser.add_argument(
        "--auto-light",
        action="store_true",
        help="Validate shared vs per-view shading on reserved pixels",
    )
    parser.add_argument(
        "--relief",
        action="store_true",
        help="Try fitting relief and its curved support across the five images",
    )
    parser.add_argument(
        "--ridges",
        action="store_true",
        help="Search for additional paired ridges and verify rendered gains",
    )
    parser.add_argument(
        "--warp",
        action="store_true",
        help="Try multiscale volumetric deformation with locked details",
    )
    parser.add_argument(
        "--cavity",
        action="store_true",
        help="Test an upright circular vessel with a floor thickness prior of 1.25 times the wall",
    )
    parser.add_argument(
        "--planes",
        action="store_true",
        help="Refine supported planar patches and test a beveled rectangular recess",
    )
    parser.add_argument(
        "--nested",
        action="store_true",
        help="Test a recess containing multiple raised details",
    )
    parser.add_argument(
        "--rim",
        action="store_true",
        help="Refine the seam of an accepted planes or nested cut",
    )
    parser.add_argument(
        "--check-surface",
        action="store_true",
        help="Anchor fold repair to verified pre-refinement vertices",
    )
    args = parser.parse_args()
    run(
        args.folder,
        args.output,
        args.cpu,
        args.feet,
        args.auto_light,
        args.relief,
        args.ridges,
        args.warp,
        args.cavity,
        args.planes,
        args.nested,
        args.rim,
        args.check_surface,
    )
