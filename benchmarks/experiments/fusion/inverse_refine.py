"""Experimental CPU refinement of aligned clay views on an unpainted static GLB."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import trimesh
from inverse import optimize
from lod_repair import decimate, fix, issues, meshlab, pm, validate
from paint_guard import inspect
from review_glb import review, review_files

from viewsculpt import Mesh, prepare
from viewsculpt.images import ROT


def regular(obj, smooth, length):
    s = meshlab(obj)
    if smooth:
        s.apply_coord_laplacian_smoothing(stepsmoothnum=smooth, cotangentweight=False)
    s.meshing_isotropic_explicit_remeshing(
        iterations=4, targetlen=pm.PureValue(length), adaptive=False, featuredeg=95
    )
    return Mesh(s.current_mesh().vertex_matrix(), s.current_mesh().face_matrix())


def stages(base, views, count=16, tension=1.0, **opts):
    fixed, h = fix(base)
    for i, (smooth, length, steps, rate, tether) in enumerate(
        [
            (count, 0.014, 40, 0.34, 0.045),
            (2, 0.009, 35, 0.22, 0.04),
            (1, 0.0065, 20, 0.135, 0.035),
        ]
    ):
        obj = regular(fixed, smooth, length)
        print(i, len(obj.faces), flush=True)
        result = optimize(
            obj,
            views,
            steps=steps,
            radius=6,
            rate=rate,
            tether=tether * tension,
            **opts,
        )
        fixed, h = fix(result, steps=35)
        print("fixed", len(h), flush=True)
        yield fixed


def run(source, images, folder, passes=3, shared=False):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Choose an empty output directory")
    if source.suffix.lower() != ".glb" or len(images) < 2 or not 1 <= passes <= 3:
        raise ValueError(
            "Use one static GLB and at least two calibrated images, 1 to 3 passes"
        )
    scene = trimesh.load(source, force="scene", process=False)
    if (
        len(scene.geometry) != 1
        or len(scene.graph.nodes_geometry) != 1
        or next(iter(scene.geometry.values())).visual.kind is not None
    ):
        raise ValueError("Only a single unpainted mesh is supported")
    views = prepare(images, 384, aligned=True)
    src = Mesh.load(source)
    euler = validate(src)
    screening = inspect(src, views)
    if any(t["reason"] for t in screening.values()):
        raise ValueError(screening)
    before = review(src, views)
    files = [source]
    log = []
    folder.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(stages(src, views, pooled=shared, grazing=shared), 1):
        if len(m.faces) > 80000:
            m = fix(decimate(m, 80000))[0]
        with TemporaryDirectory() as work:
            tmp = Path(work) / "pass.glb"
            m.save(tmp)
            obj = Mesh.load(tmp)
            validate(obj, euler)
            bad, stats = issues(obj)
            if len(bad):
                raise ValueError(stats)
            after = review(obj, views)
            losses = {
                k: v["iou"] - after["views"][k]["iou"]
                for k, v in before["views"].items()
            }
            record = dict(stage=i, faces=len(obj.faces), iou_drop=losses, **stats)
            record["warning"] = max(losses.values()) > 0.01 or bool(
                set(after["warnings"]) - set(before["warnings"])
            )
            out = folder / f"trial-{i}.glb"
            with out.open("xb") as stream:
                stream.write(tmp.read_bytes())
            files.append(out)
            log.append(record)
        if i == passes:
            break
    review_files(files, views, folder)
    (folder / "checks.json").write_text(
        json.dumps(
            dict(screening=screening, shared=shared, checks=log),
            indent=2,
            allow_nan=False,
        )
    )
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    for k in ROT:
        parser.add_argument("--" + k, type=Path, required=k == "front")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Shared camera-space lighting and grazing-angle weights",
    )
    args = parser.parse_args()
    print(
        run(
            args.source,
            {k: getattr(args, k) for k in ROT if getattr(args, k)},
            args.output,
            args.passes,
            args.shared,
        )
    )
