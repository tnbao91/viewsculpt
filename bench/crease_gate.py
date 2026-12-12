from crease_cases import fixture
from freeform import Mesh, reference, root
from limb_transfer import truth
from sweep_probe import names, photo

from viewsculpt import prepare

out = root.parent / "crease"


def load(tag):
    ref = (
        fixture(tag)
        if tag in ("steps", "ramp")
        else truth(tag)
        if tag in ("clean-up", "double")
        else reference(tag)
    )
    p = root / f"detail-{tag}.glb"
    if not p.exists():
        p = out.parent / "detail" / "release" / f"replay-{tag}.glb"
    return (
        ref,
        prepare({k: photo(*ref.render(k, 192)) for k in names}, 192, aligned=True),
        Mesh.load(p),
    )
