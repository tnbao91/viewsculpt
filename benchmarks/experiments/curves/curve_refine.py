"""Experimental CPU reconstruction of paired clay ridges from registered square views."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from curve_adjust import select
from curve_build import build, paths
from curve_detect import proposals
from curve_fit import prepare_data
from curve_search import search
from curve_smooth import smooth
from lod_repair import decimate, fix, issues, validate
from paint_guard import inspect
from part_refine import order
from review_glb import review_files

from viewsculpt import Mesh, prepare


def run(source, images, folder, parts_file=None):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Choose an empty output directory")
    if (
        source.suffix.lower() != ".glb"
        or "front" not in images
        or not set(images) & {"left", "right", "top", "bottom"}
    ):
        raise ValueError("Use a GLB, front and at least one orthogonal view")
    scene = trimesh.load(source, force="scene", process=False)
    if (
        len(scene.geometry) != 1
        or len(scene.graph.nodes_geometry) != 1
        or next(iter(scene.geometry.values())).visual.kind is not None
    ):
        raise ValueError("Only a single static unpainted mesh is supported")
    src = Mesh.load(source)
    euler = validate(src)
    if issues(src)[0].size:
        raise ValueError("Repair input self intersections first")
    views = prepare({k: images[k] for k in order if k in images}, 192, aligned=True)
    check = inspect(src, views)
    if any(row["reason"] for row in check.values()):
        raise ValueError(check)
    data = prepare_data(src, views)
    rows = [search(c, p, data) for c, p in proposals(src, views)]
    selected = select(rows, data)
    log = dict(
        views=[v.name for v in views],
        screening=check,
        proposed=rows,
        accepted=selected,
        exports={},
    )
    files = [source]
    folder.mkdir(parents=True, exist_ok=True)
    if selected:
        base = src
        if parts_file:
            params = np.array(json.loads(parts_file.read_text())["parts"])
            if params.size and (
                params.ndim != 2
                or params.shape[1] != 8
                or not np.isfinite(params).all()
                or np.any(params[:, 2:5] <= 0)
            ):
                raise ValueError("Invalid fitted part parameters")
            base = smooth(src, params, 192, 4)
        obj = build(base, paths(selected, 192), 192, 0.2, 1.3)
        with TemporaryDirectory() as tmp:
            for key in ["full", "reduced"]:
                if key == "reduced" and len(obj.faces) <= 80000:
                    continue
                m = obj if key == "full" else fix(decimate(obj, 80000))[0]
                path = Path(tmp) / "trial.glb"
                m.save(path)
                out = Mesh.load(path)
                validate(out, euler)
                bad, stats = issues(out)
                if len(bad):
                    raise ValueError(stats)
                log["exports"][key] = dict(euler=euler, faces=len(out.faces), **stats)
                final = folder / f"{key}.glb"
                with final.open("xb") as f:
                    f.write(path.read_bytes())
                files.append(final)
    review_files(files, views, folder)
    (folder / "curves.json").write_text(json.dumps(log, indent=2, allow_nan=False))
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    for k in order:
        parser.add_argument("--" + k, type=Path, required=k == "front")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--parts",
        type=Path,
        help="Enable pre-smoothing and preserve the analytic parts in this matching parts.json",
    )
    args = parser.parse_args()
    print(
        run(
            args.source,
            {k: getattr(args, k) for k in order if getattr(args, k)},
            args.output,
            args.parts,
        )["exports"]
    )
