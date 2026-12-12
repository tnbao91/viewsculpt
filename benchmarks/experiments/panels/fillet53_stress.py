"""Detector only. Keep the baseline geometry fixed while disturbing the input pixels."""

import io
from dataclasses import replace

import numpy as np
from edge49_review import save
from fillet53_run import dst, images
from PIL import Image
from scipy.ndimage import gaussian_filter, shift

from viewsculpt import Mesh, prepare
from viewsculpt.fillet import detect


def transform(rgb, k, rng):
    a = rgb.astype(float)
    if k == "blur":
        a = gaussian_filter(a, (0.65, 0.65, 0))
    if k == "noise":
        a += rng.normal(0, 2, a.shape[:2])[:, :, None]
    if k == "jpeg":
        fp = io.BytesIO()
        Image.fromarray(rgb).save(fp, format="JPEG", quality=90)
        a = np.array(Image.open(fp))
    if k == "offset":
        a = shift(a, (0.25, 0.25, 0), order=1, mode="nearest")
    if k == "dim":
        a *= 0.8
    return np.round(np.clip(a, 0, 255)).astype("uint8")


if __name__ == "__main__":
    rows = []
    rng = np.random.default_rng(5330)
    for t in "loft short tall angle-loft angle-short angle-tall tray shallow bin dock plate side locker frame tile channel deck angle-deck raised thin low".split():
        vs = prepare(images(t), 192, aligned=True)
        m = Mesh.load(dst / f"{t}-before.glb")
        for k in ["original", "blur", "noise", "jpeg", "offset", "dim"]:
            change = [replace(v, rgb=transform(v.rgb, k, rng)) for v in vs]
            try:
                _, _, p = detect(m, change)
                found = p["view"]
            except ValueError:
                found = "none"
            rows.append(
                dict(
                    tag=t,
                    kind=k,
                    expected="right"
                    if t == "side"
                    else (
                        "negative"
                        if t
                        in "frame tile channel deck angle-deck raised thin low".split()
                        else "front"
                    ),
                    found=found,
                )
            )
        print(t, [r["kind"] for r in rows[-6:] if r["found"] != "none"], flush=True)
    save(dst / "stress.csv", rows)
