import numpy as np
from scipy import ndimage as nd
from tube_cases import Mesh, dest, pics, ref, tags
from tube_holdout import inputs, shape

from viewsculpt import prepare
from viewsculpt.clay_math import pooled_light


def check(tag):
    native = tag in tags
    data = pics(ref(tag)) if native else inputs(shape(tag))
    obj = Mesh.load(
        (dest.parent / "before-guard" if tag == "slit" else dest)
        / (("cpu-" if native else "probe-") + tag + ".glb")
    )
    vs = prepare(data, 192, aligned=True)
    samples = []
    items = []
    for v in vs:
        z, p = obj.render(v.name, 192)
        mask = nd.binary_erosion(v.mask) & np.isfinite(z)
        img = v.rgb.mean(2)
        samples.append((p[mask], img[mask]))
        items.append((p, img, mask, np.isfinite(z)))
    lit, dark = pooled_light(samples)
    for v, (p, img, mask, m) in zip(vs, items, strict=True):
        error = np.where(
            mask,
            abs(img - np.maximum(p @ lit[:3] + lit[3], p @ dark[:3] + dark[3])),
            0.0,
        )
        gaps = m & ~v.mask

        def peak(a):
            return int(
                np.bincount(nd.label(a, structure=np.ones((3, 3)))[0].ravel())[1:].max(
                    initial=0
                )
            )

        print(
            tag,
            v.name,
            int(gaps.sum()),
            peak(gaps),
            int((error > 28).sum()),
            peak(error > 28),
            round((nd.uniform_filter(error, 5)).max(), 2),
            flush=True,
        )


if __name__ == "__main__":
    for t in ["slit", "ring", "wave", "petal", *tags]:
        check(t)
