import numpy as np
from fusion_report import summarize
from lod_repair import decimate, fix, meshlab, pm
from micro_surface import divide, mark, solve
from model_audit import OUT, names
from signal_audit import dest, detail, target

from audit import plot
from viewsculpt import Mesh, prepare

folder = dest.parent / "lod"


def run():
    views = prepare({k: OUT / "otter" / f"{k}.png" for k in names}, 384, aligned=True)
    gt = target()[0]
    base = Mesh.load(dest.parent / "weighted/trial/weighted-support.glb")
    candidates = {
        "Reference": gt,
        "Previous 80k": Mesh.load(folder / "verified/otter-80000.glb"),
    }
    for name in ["fine", "isotropic", "rounded"]:
        s = meshlab(fix(base)[0])
        s.apply_coord_taubin_smoothing(stepsmoothnum=12 if name != "rounded" else 60)
        if name != "fine":
            s.meshing_isotropic_explicit_remeshing(
                iterations=4,
                targetlen=pm.PureValue(0.009),
                adaptive=False,
                featuredeg=65,
            )
        mesh = Mesh(s.current_mesh().vertex_matrix(), s.current_mesh().face_matrix())
        print(name, len(mesh.faces), flush=True)
        mesh = divide(mesh, mark(mesh, views))
        for bending in (1100,):
            fitted = solve(mesh, views, steps=4, bending=bending, directional=True)
            obj, h = fix(decimate(fix(fitted)[0], 80000))
            key = f"{name}-{bending}"
            obj.save(folder / f"{key}.glb")
            stats = summarize(obj, gt)
            print(
                key,
                stats["iou"],
                stats["normal_deg"],
                [
                    detail(obj.render(a, 384), 384, a)["line_corr"]
                    for a in ["front", 37, -40]
                ],
                flush=True,
            )
            candidates[key] = obj
            plot(
                "lod/fine.png",
                {
                    k: Mesh((o.vertices - np.array([-0.065, 0.375, 0])) * 1.67, o.faces)
                    for k, o in candidates.items()
                },
                ["front", 37, -40],
            )


if __name__ == "__main__":
    run()
