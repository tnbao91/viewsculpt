"""Package exact float32 GLB positions with normals for offline synchronized inspection."""

import base64

from rib54_panel import meshes
from rib54_run import dst, root

from viewsculpt.mesh import normals

tags = "bin blur-bin pair triple flank cross haze locker dock blur-loft softbar".split()


def encode(m):
    v = m.vertices.astype("<f4")
    n = normals(m.vertices, m.faces).astype("<f4")
    f = m.faces.astype("<u4")
    return [base64.b64encode(x.tobytes()).decode("ascii") for x in (v, n, f)]


if __name__ == "__main__":
    import json

    for t in tags:
        payload = json.dumps([encode(m) for m in meshes(t)], separators=(",", ":"))
        (dst / f"orbit-{t}.js").write_text(f'loadMeshes("{t}",{payload})')
    (dst / "orbit.html").write_text(
        (root / "orbit.html").read_text().replace("__TAGS__", json.dumps(tags))
    )
