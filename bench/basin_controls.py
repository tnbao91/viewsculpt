"""The cavity step must abstain on earlier non-vessel objects."""

from arch_fixture import pics
from band_unseen import model
from fair_build import Mesh, ref, root

import viewsculpt
from viewsculpt.basin import checked
from viewsculpt.images import prepare

assert "/shell/final/isolate/" in viewsculpt.__file__
base = root.parent / "band"
for path in sorted((base / "release").glob("*.glb")) + [base / "unseen/cabinet.glb"]:
    tag = path.stem
    obj = model(tag) if tag == "cabinet" else ref(tag)
    views = prepare(pics(obj), 192, aligned=True)
    try:
        checked(Mesh.load(path), views)
    except ValueError as exc:
        print(tag, exc, flush=True)
    else:
        raise AssertionError(tag)
