"""Three unseen cap shapes on a spheroid with a front-only painted decoy."""

import json

import numpy as np
import trimesh
from inverse import calibrate
from lod_repair import issues, validate
from model_audit import ROOT, names, photo
from part_build import blank, infer, join
from part_fit import parts

from audit import plot
from viewsculpt import Mesh, prepare


def blob(center, radii, subdiv):
    s = trimesh.creation.icosphere(subdivisions=subdiv)
    s.vertices = (s.vertices * radii + center) / 96
    return s


def run():
    body = blob([0, 0, 0], [66, 62, 46], 6)
    src = Mesh(body.vertices.copy(), body.faces.copy())
    centers = [[-34, 15, 39], [26, 29, 36], [8, -22, 44]]
    dims = [[9, 6, 6], [6, 7, 5], [10, 8, 6]]
    bosses = [blob(c, r, 4) for c, r in zip(centers, dims)]
    full = trimesh.util.concatenate([body, *bosses])
    gt = Mesh(full.vertices.copy(), full.faces.copy())
    models = {"True caps": gt, "Smooth input": src}
    report = {}
    for label in ["raised", "painted"]:
        views = prepare(
            {
                a: photo(
                    *(gt if label == "raised" or a == "front" else src).render(a, 192)
                )
                for a in names
            },
            192,
            aligned=True,
        )
        light = calibrate(src, views, True)[0][-2:]
        raw = parts(views[0], light)
        ps = infer(src, views)
        print(label, len(raw), len(ps), np.array(ps).round(2), flush=True)
        report[label] = dict(
            raw=len(raw), accepted=len(ps), params=np.array(ps).tolist()
        )
        if ps:
            candidate = join(blank(src, ps, 192, 1.24, 0.18), ps, 192)
            path = ROOT / f"audit/parts/{label}.glb"
            candidate.save(path)
            candidate = Mesh.load(path)
            validate(candidate, 2)
            assert not issues(candidate)[0].size
            models[label] = candidate
        else:
            models[label] = src
    (ROOT / "audit/parts/holdout.json").write_text(
        json.dumps(dict(centers=centers, radii=dims, results=report), indent=2)
    )
    plot("parts/holdout.png", models, ["front", 37, -40])


if __name__ == "__main__":
    run()
