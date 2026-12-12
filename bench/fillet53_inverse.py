"""Oracle for known resampling filters. Is lost contrast or missing phase the issue?"""

from dataclasses import replace

import numpy as np
from edge49_review import save
from fillet53_run import dst, images
from fillet53_stress import transform
from scipy.ndimage import gaussian_filter, shift

from viewsculpt import Mesh, prepare
from viewsculpt.fillet import detect


def undo(a, k):
    size = 224
    h = np.zeros((size, size))
    h[size // 2, size // 2] = 1
    if k == "blur":
        h = gaussian_filter(h, 0.65)
    else:
        h = shift(h, (0.25, 0.25), order=1)
    kernel = np.fft.rfft2(np.fft.ifftshift(h))
    inv = kernel.conj() / (abs(kernel) ** 2 + 0.001)
    g = np.pad(a.mean(2), 16, mode="edge")
    x = np.fft.irfft2(np.fft.rfft2(g) * inv)[16:-16, 16:-16]
    return np.broadcast_to(x[:, :, None], a.shape)


if __name__ == "__main__":
    rows = []
    for t in "loft short tall angle-loft angle-short angle-tall tray shallow bin dock plate side locker frame tile channel deck angle-deck raised thin low".split():
        m = Mesh.load(dst / f"{t}-before.glb")
        vs = prepare(images(t), 192, aligned=True)
        for kind in ["blur", "offset"]:
            change = [
                replace(v, rgb=undo(transform(v.rgb, kind, None), kind)) for v in vs
            ]
            try:
                _, _, p = detect(m, change)
            except ValueError:
                p = {"view": "none"}
            rows.append(dict(tag=t, kind=kind, found=p["view"], bounds=p.get("box")))
        print(t, [r["found"] for r in rows[-2:]], flush=True)
    save(dst / "inverse.csv", rows)
