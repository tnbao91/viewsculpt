"""Repair local folds, then verify the actual float32 export."""

import numpy as np
import pymeshlab as pm
from igl.predicates import find_self_intersections
from scipy.sparse import coo_matrix

from viewsculpt import Mesh


def meshlab(obj):
    s = pm.MeshSet()
    s.add_mesh(pm.Mesh(obj.vertices, obj.faces))
    return s


def issues(obj):
    s = meshlab(obj)
    s.compute_selection_by_self_intersections_per_face()
    selected = np.flatnonzero(s.current_mesh().face_selection_array())
    _, pairs, _ = find_self_intersections(obj.vertices, obj.faces)
    return np.union1d(selected, pairs), dict(
        pairs=len(pairs), meshlab_faces=len(selected)
    )


def fix(obj, steps=20):
    f = obj.faces
    v = obj.vertices.astype("f").astype(float)
    a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(v), len(v))).tocsr()
    adj += adj.T
    count = np.maximum(adj.sum(1).A1, 1)
    history = []
    for iteration in range(steps + 1):
        mesh = Mesh(v, f)
        bad, stats = issues(mesh)
        history.append(stats)
        if not len(bad):
            return mesh, history
        if iteration == steps:
            break
        flag = np.zeros(len(v))
        flag[f[bad]] = 1
        # Expand the relaxation radius only for persistent collisions.
        for _ in range(min(5, 1 + iteration // 3)):
            flag = np.maximum(flag, (adj @ flag > 0) * (0.28 if iteration < 3 else 0.6))
        delta = (adj @ v) / count[:, None] - v
        v = (v + flag[:, None] * 0.52 * delta).astype("f").astype(float)
    raise ValueError(f"Unresolved self-intersection {history}")


def decimate(obj, target, optimal=True):
    s = meshlab(obj)
    s.meshing_decimation_quadric_edge_collapse(
        targetfacenum=target,
        preservetopology=True,
        preservenormal=True,
        optimalplacement=optimal,
        qualitythr=0.35,
    )
    return Mesh(s.current_mesh().vertex_matrix(), s.current_mesh().face_matrix())


def validate(obj, expected=None):
    import trimesh

    tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    if (
        not tm.is_volume
        or tm.body_count != 1
        or np.any(tm.area_faces < 1e-12)
        or len(tm.split(only_watertight=False)) != 1
        or (expected is not None and tm.euler_number != expected)
    ):
        raise ValueError(
            "Expected one closed, consistently oriented volume with unchanged Euler number and no tiny faces"
        )
    return int(tm.euler_number)


def export(source, output, count=None):
    from tempfile import TemporaryDirectory

    import trimesh

    if source.suffix.lower() != ".glb" or output.suffix.lower() != ".glb":
        raise ValueError("Expected GLB files")
    if output.exists():
        raise FileExistsError(output)
    scene = trimesh.load(source, force="scene", process=False)
    if (
        len(scene.geometry) != 1
        or len(scene.graph.nodes_geometry) != 1
        or next(iter(scene.geometry.values())).visual.kind is not None
    ):
        raise ValueError("Only single unpainted geometry is supported")
    obj = Mesh.load(source)
    if count is not None and not 4 <= count < len(obj.faces):
        raise ValueError("Invalid face target")
    euler = validate(obj)
    fixed, history = fix(obj)
    validate(fixed, euler)
    reduced = []
    if count is not None:
        fixed, reduced = fix(decimate(fixed, count))
    with TemporaryDirectory() as work:
        from pathlib import Path

        tmp = Path(work) / "mesh.glb"
        fixed.save(tmp)
        result = Mesh.load(tmp)
        validate(result, euler)
        bad, stats = issues(result)
        if len(bad):
            raise ValueError(stats)
        output.parent.mkdir(exist_ok=True, parents=True)
        with output.open("xb") as f:
            f.write(tmp.read_bytes())
    return dict(
        source_faces=len(obj.faces),
        repair=history,
        after_reduction=reduced,
        faces=len(result.faces),
        euler=euler,
        **stats,
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--faces", type=int)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output, args.faces), indent=2))
