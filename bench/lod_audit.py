"""Compare geometric reduction on the same exported GLBs without using truth in simplification."""

import csv
import ctypes as ct
import sys

import fast_simplification as fs
import meshoptimizer as mo
import numpy as np
import trimesh
from fusion_report import summarize
from model_audit import OUT
from signal_audit import dest as micro
from signal_audit import detail
from weighted_audit import topology

from audit import plot
from viewsculpt import Mesh
from viewsculpt.mesh import normals

dest = micro.parent / "lod"
dest.mkdir(exist_ok=True)


def simplify(obj, count, method):
    if not 4 <= count < len(obj.faces):
        raise ValueError("Invalid face target")
    if obj.colors is not None:
        raise ValueError("Unpainted geometry only")
    if method == "quadric":
        v, f = fs.simplify(obj.vertices.copy(), obj.faces.copy(), target_count=count)
        return Mesh(v, f.astype("i"))
    v = np.ascontiguousarray(obj.vertices, dtype="f")
    idx = np.ascontiguousarray(obj.faces.ravel(), dtype=np.uint32)
    out = np.empty_like(idx)
    kw = dict(target_index_count=count * 3, target_error=1.0)
    if method == "geometry":
        n = mo.simplify(out, idx, v, **kw)
    else:
        normal = np.ascontiguousarray(normals(obj.vertices, obj.faces), dtype="f")
        weights = np.full(3, float(method), dtype="f")
        # The Python 0.2.30a0 wrapper leaves the attribute-aware signature unset.
        from meshoptimizer.simplifier import lib

        fn = lib.meshopt_simplifyWithAttributes
        if fn.argtypes is None:
            U, F, S = ct.POINTER(ct.c_uint), ct.POINTER(ct.c_float), ct.c_size_t
            fn.argtypes = [
                U,
                U,
                S,
                F,
                S,
                S,
                F,
                S,
                F,
                S,
                ct.POINTER(ct.c_ubyte),
                S,
                ct.c_float,
                ct.c_uint,
                F,
            ]
            fn.restype = S
        n = mo.simplify_with_attributes(out, idx, v, normal, weights, **kw)
    keep, inverse = np.unique(out[:n], return_inverse=True)
    return Mesh(obj.vertices[keep], inverse.reshape(-1, 3).astype("i"))


def inspect(obj):
    t = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    return dict(
        **topology(obj),
        winding=bool(t.is_winding_consistent),
        tiny=int((t.area_faces < 1e-12).sum()),
        volume=float(t.volume),
    )


def run(tag):
    source = micro / "verified" / tag / "candidate.glb"
    obj = Mesh.load(source)
    ref = Mesh.load(OUT / "otter/truth.glb") if tag == "otter" else obj
    models = {"Source": obj}
    with (dest / f"{tag}.csv").open("w") as file:
        writer = None
        for count in [len(obj.faces), 80000, 40000, 20000, 10000]:
            for method in (
                ["source"]
                if count == len(obj.faces)
                else ["geometry", "0.01", "0.1", "quadric"]
            ):
                path = source
                if method != "source":
                    path = dest / f"{tag}-{method}-{count}.glb"
                    simplify(obj, count, method).save(path)
                m = Mesh.load(path)
                row = dict(
                    asset=tag,
                    method=method,
                    requested=count,
                    faces=len(m.faces),
                    size=path.stat().st_size,
                    **inspect(m),
                    **summarize(m, ref),
                )
                if tag == "otter":
                    for a in ["front", 37, -40]:
                        row.update(
                            {
                                f"{a}_{k}": v
                                for k, v in detail(m.render(a, 384), 384, a).items()
                            }
                        )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                print(
                    tag,
                    method,
                    len(m.faces),
                    row["watertight"],
                    row["euler"],
                    row["components"],
                    *(
                        round(float(row[k]), 4)
                        for k in ["iou", "normal_deg", "detail_corr", "front_line_corr"]
                        if k in row
                    ),
                    flush=True,
                )
                if count == 40000:
                    models[method] = m
    center, scale = ([-0.07, 0.375, 0], 1.7) if tag == "otter" else ([0, 0.48, 0], 1.9)
    plot(
        f"lod/{tag}.png",
        {
            k: Mesh((v.vertices - np.array(center)) * scale, v.faces)
            for k, v in models.items()
        },
        ["front", 37, -40],
    )


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["otter", "knight"]:
        run(tag)
