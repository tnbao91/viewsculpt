"""Experimental ellipsoid fitting for registered, unpainted diffuse clay meshes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from lamp import at, lights
from lod_repair import decimate, fix, issues, validate
from paint_guard import inspect
from part_build import blank, infer, join
from part_evidence import evidence
from part_fit import nested
from review_glb import review_files

from viewsculpt import Mesh, prepare

order = ["front", "left", "back", "right", "top", "bottom"]


def run(source, images, folder, *, adaptive=False):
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
    obj = Mesh.load(source)
    euler = validate(obj)
    if issues(obj)[0].size:
        raise ValueError("Repair input self intersections first")
    views = prepare({k: images[k] for k in order if k in images}, 192, aligned=True)
    screening = inspect(obj, views)
    if any(row["reason"] for row in screening.values()):
        raise ValueError(screening)
    ps = infer(obj, views)
    light = lights(obj, views)
    renders = [obj.render(v.name, 192)[0] for v in views]
    extra = [
        q
        for p in ps
        if (q := nested(p, views[0], at(light, views[0].name))) is not None
    ]
    log = dict(
        screening=screening,
        parts=np.array(ps).tolist(),
        secondary=np.array(extra).tolist(),
        support=[evidence(p, views, renders, light) for p in ps],
        exports={},
    )
    folder.mkdir(exist_ok=True, parents=True)
    paths = [source]
    if ps:
        if adaptive:
            from edge_parts import alternatives

            full, log["selection"] = alternatives(obj, views, ps, extra)
            if full is obj:
                log["parts"] = []
                log["secondary"] = []
                log["support"] = []
        else:
            base = blank(obj, ps, 192, 1.24, 0.18)
            full = join(base, [*ps, *extra], 192)
        for label in ["full", "reduced"]:
            if label == "reduced" and len(full.faces) <= 80000:
                continue
            m = full if label == "full" else fix(decimate(full, 80000))[0]
            with TemporaryDirectory() as temp:
                tmp = Path(temp) / "out.glb"
                m.save(tmp)
                out = Mesh.load(tmp)
                validate(out, euler)
                bad, stats = issues(out)
                if len(bad):
                    raise ValueError(stats)
                path = folder / f"{label}.glb"
                with path.open("xb") as f:
                    f.write(tmp.read_bytes())
                paths.append(path)
                log["exports"][label] = dict(faces=len(out.faces), euler=euler, **stats)
    review_files(paths, views, folder)
    (folder / "parts.json").write_text(json.dumps(log, indent=2, allow_nan=False))
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    for k in order:
        parser.add_argument("--" + k, type=Path, required=k == "front")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        run(
            args.source,
            {k: getattr(args, k) for k in order if getattr(args, k)},
            args.output,
        )["exports"]
    )
