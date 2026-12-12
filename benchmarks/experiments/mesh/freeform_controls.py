import sys

from freeform import Mesh, review, root, samples, verify
from topo_probe import OUT, inputs

from viewsculpt import clay

for tag in sys.argv[1:]:
    p = root.parent / "organic" / tag / "reference.glb"
    ref = Mesh.load(p if p.exists() else OUT / tag / "truth.glb")
    m = Mesh.load(root.parent / "tracks/release" / f"{tag}.glb")
    vs = inputs(tag)
    refs = dict(samples(ref))
    error = clay.measure(m, vs)
    q, info = clay.relight(m, vs, error)
    q.save(root / f"polished-{tag}.glb")
    obj = Mesh.load(root / f"polished-{tag}.glb")
    print(
        tag,
        error,
        info.get("after"),
        info.get("selected"),
        info["accepted"],
        verify(obj, None),
        review(m, refs),
        review(obj, refs),
        flush=True,
    )
