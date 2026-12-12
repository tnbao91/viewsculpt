import sys

import numpy as np
from groove_detect import current
from limb_transfer import dest, truth
from pigment_cases import Mesh, images, names, out, photo, shape

from viewsculpt import prepare
from viewsculpt.pigment import separate

folder = out.parent / "arches"


def case(tag):
    if tag in ("ottoman", "joined", "round", "tortoise", "beam"):
        from arch_fixture import model, pics

        ref = model(tag)
        return (
            ref,
            prepare(pics(ref), 192, aligned=True),
            Mesh.load(folder / f"pigment-final-{tag}.glb"),
        )
    if tag in ("spot", "orb", "panel", "stripe", "rib"):
        ref = shape(tag)
        vs, _ = separate(prepare(images(ref, tag), 192, aligned=True))
        obj = Mesh.load(out / f"pigment-{tag}.glb")
    elif tag in ("stool", "rack", "stagger"):
        ref = truth(tag)
        vs = prepare({k: photo(*ref.render(k, 192)) for k in names}, 192, aligned=True)
        obj = Mesh.load(dest / f"pairs-{tag}.glb")
    else:
        ref, vs, _, obj = current(tag)
    return ref, vs, obj


def runs(m):
    return np.flatnonzero(np.diff(np.r_[False, m, False])).reshape(-1, 2)


if __name__ == "__main__":
    from body_probe import grid
    from scipy import ndimage as nd

    for tag in sys.argv[1:]:
        ref, vs, obj = case(tag)
        a, b = [grid(o, 192, 0, 192) for o in (ref, obj)]
        d = {v.name: v.mask for v in vs}
        print(tag)
        last = np.where(d["front"])[0].max()
        for j in range(last - 38, last + 1, 2):

            def bounds(vol):
                return [
                    (r.start, r.stop, c.start, c.stop)
                    for r, c in nd.find_objects(nd.label(vol[j])[0])
                    if (r.stop - r.start) * (c.stop - c.start) > 25
                ]

            print(
                j,
                runs(d["front"][j]).ravel(),
                runs(d["left"][j]).ravel(),
                bounds(a),
                bounds(b),
            )
