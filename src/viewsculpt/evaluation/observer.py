"""Evaluate independent final GLBs, without generating, fitting or saving meshes."""

import hashlib
from pathlib import Path

import numpy as np

from ..rendering.metal import renderer
from ..views import ROT, load
from .diagnostics import surface_checks
from .metrics import score, silhouette


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_mesh(path):
    if path.suffix.lower() != ".glb":
        raise ValueError(f"Expected a final GLB file: {path}")
    import trimesh

    # Keep scene transforms, skip textures and avoid vertex welding or repair.
    mesh = trimesh.load(path, force="mesh", process=False, skip_materials=True)
    if (
        not isinstance(mesh, trimesh.Trimesh)
        or not len(mesh.faces)
        or not np.isfinite(mesh.vertices).all()
        or mesh.faces.min() < 0
        or mesh.faces.max() >= len(mesh.vertices)
    ):
        raise ValueError(f"Empty or invalid geometry: {path}")
    return mesh


def geometry_checks(mesh):
    faces = mesh.faces
    a, b, c = mesh.vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return dict(
        surface_area=float(area.sum()),
        zero_area_faces=int((area == 0).sum()),
        boundary_edges=int((counts == 1).sum()),
        nonmanifold_edges=int((counts > 2).sum()),
    )


def quality(views, size):
    """Four side views determine the original gate. Other views validate independently."""
    sides = ("front", "left", "back", "right")
    keys = [k for k in sides if k in views] or list(views)
    if not keys:
        return None
    mean = float(np.mean([views[k]["iou"] for k in keys]))
    worst = min(views[k]["iou"] for k in keys)
    edge = float(np.mean([views[k]["edge_p95_px"] for k in keys]))
    return dict(
        score=0.75 * mean + 0.25 * worst - edge / size,
        mean_iou=mean,
        min_iou=worst,
        edge_p95_px=edge,
        scored_views=keys,
        validation_views=sorted(set(views) - set(keys)),
        target=dict(mean_iou=0.97, min_iou=0.95),
        silhouette_passed=(mean >= 0.97 and worst >= 0.95)
        if set(sides) <= views.keys()
        else None,
    )


def compare_view(expected, actual):
    a, b = np.isfinite(expected[0]), np.isfinite(actual[0])
    if not (a & b).any():
        return dict(**silhouette(a, b), status="no_overlap")
    return score(expected, actual)


def evaluate(file, *, images=None, reference=None, angles=(37,), size=192):
    """Measure one final asset in its original frame, without fitting or generation."""
    path = Path(file)
    before = digest(path)
    mesh = read_mesh(path)
    views = {}
    comparisons = {}
    if reference and not angles:
        raise ValueError("Supply at least one comparison angle")
    inputs = {}
    for name, image in (images or {}).items():
        if name not in ROT:
            raise ValueError(f"Unknown view {name}")
        rgb, mask, _ = load(image)
        if mask.shape[0] != mask.shape[1] or (inputs and len(mask) != size):
            raise ValueError("Reference images must be square and equally sized")
        size = len(mask)
        inputs[name] = (rgb, mask)

    truth = read_mesh(Path(reference)) if reference else None
    if inputs or truth is not None:
        with renderer(size) as render:
            for name, (rgb, mask) in inputs.items():
                z, normal = render(mesh, name)
                views[name] = {
                    **silhouette(mask, np.isfinite(z)),
                    **surface_checks(rgb, mask, z, normal),
                }
            if truth is not None:
                # Keep only one pair of depth and normal maps in memory.
                for angle in angles:
                    view = angle if angle in ROT else float(angle)
                    if view not in ROT and not np.isfinite(view):
                        raise ValueError("Invalid angle")
                    comparisons[str(angle)] = compare_view(
                        render(truth, view), render(mesh, view)
                    )

    if before != digest(path):
        raise RuntimeError(f"File changed during evaluation: {path}")
    return dict(
        mode="observe",
        renderer="Metal" if inputs or reference else None,
        frame="as_exported",
        size=size,
        file=str(file),
        sha256=before,
        vertices=len(mesh.vertices),
        triangles=len(mesh.faces),
        bounds=[mesh.vertices.min(0).tolist(), mesh.vertices.max(0).tolist()],
        geometry=geometry_checks(mesh),
        images=views,
        reference=comparisons,
        quality=quality(views, size),
    )
