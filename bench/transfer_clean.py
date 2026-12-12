"""Conservative single-solid preflight for small fusion artifacts."""

import numpy as np
import trimesh
from lod_repair import validate

from viewsculpt import Mesh


def clean(mesh, views):
    t = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    if not t.is_volume:
        raise ValueError("Invalid volume")
    parts = sorted(t.split(only_watertight=False), key=lambda c: -c.volume)
    if len(parts) == 1:
        return mesh, dict(components=1)
    if any(not p.is_volume for p in parts):
        raise ValueError("Non-solid fragment")
    primary = Mesh(np.asarray(parts[0].vertices), np.asarray(parts[0].faces))
    ratio = sum(p.volume for p in parts[1:]) / t.volume
    if ratio > 0.0005:
        raise ValueError("Significant disconnected component")
    lost = {}
    for v in views:
        before, after = [
            np.isfinite(m.render(v.name, len(v.mask))[0]) for m in (mesh, primary)
        ]
        missing = v.mask & before & ~after
        lost[v.name] = int(missing.sum())
        if missing.sum() > v.mask.sum() * 0.003:
            raise ValueError("Visible component loss")
    validate(primary, 2)
    return primary, dict(
        components=len(parts), removed_fraction=float(ratio), lost=lost
    )
