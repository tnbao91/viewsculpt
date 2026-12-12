"""Paint in object space before passing only five RGBA images to ViewSculpt."""

import sys

import numpy as np
import trimesh
from freeform import Mesh, reference, review, root, samples, verify
from groove_cases import fixture
from PIL import Image
from sweep_probe import names, photo

import viewsculpt
from viewsculpt.mesh import rotation

out = root.parent / "pigment"


def shape(tag):
    if tag in ("panel", "rib", "stripe", "paint"):
        return fixture("panel" if tag == "panel" else "blank")
    if tag == "orb":
        t = trimesh.creation.icosphere(subdivisions=5, radius=0.76)
        return Mesh(t.vertices * [1, 0.86, 0.72], t.faces)
    return reference(tag)


def images(ref, tag, cameras=names):
    pics = {}
    y, x = np.indices((192, 192))
    for k in cameras:
        d, g = ref.render(k, 192)
        p = (
            np.stack([x - 95.5, 95.5 - y, np.where(np.isfinite(d), d, 0)], 2)
            @ rotation(k)
            / 96
        )
        u, v, w = p.transpose(2, 0, 1)
        a = np.array(photo(d, g))
        if tag == "rib":
            m = (abs(u) < 0.46) & (abs(v - 0.20) < 0.125) & (w > 0.25)
            a[m, :3] = np.rint(a[m, :3] * [0.25, 0.78, 0.52])
        elif tag == "stripe":
            m = (abs(u) < 0.44) & (abs(v + 0.23) < 0.07) & (w > 0.25)
            a[m, :3] = np.rint(a[m, :3] * [0.71, 0.28, 0.19])
        else:
            slope = v + 0.32 * u - 0.23 * w
            for mask, dye in [
                (abs(slope + 0.18) < 0.097, [0.86, 0.37, 0.16]),
                (abs(slope - 0.22) < 0.085, [0.17, 0.49, 0.91]),
            ]:
                a[mask, :3] = np.rint(a[mask, :3] * dye)
        pics[k] = Image.fromarray(a)
    return pics


if __name__ == "__main__":
    ver = sys.argv[1]
    assert "/" + ver + "/isolate/" in viewsculpt.__file__
    for tag in sys.argv[2:]:
        obj = shape(tag)
        path = out / f"{ver}-{tag}.glb"
        pics = images(obj, tag)
        print(tag, "start", flush=True)
        try:
            opt = {} if ver == "relief19" else dict(separate_paint=True)
            result = viewsculpt.reconstruct(
                pics, aligned=True, size=192, fusion="clay", color=True, **opt
            )
            result.save(path)
            m = Mesh.load(path)
            print(tag, verify(m, None), review(m, dict(samples(obj))), flush=True)
        except ValueError as e:
            print(tag, e, flush=True)
