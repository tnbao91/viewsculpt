"""Probe material changes at subpixel edges and where lighting violates the prior."""

import csv
from dataclasses import replace

import numpy as np
from groove_cases import painted
from pigment_cases import images, out, photo, shape
from scipy import ndimage as nd

from viewsculpt import prepare


def variations(tag):
    ref = shape(tag)
    vs = prepare(images(ref, tag), 192, aligned=True)
    pure = [
        replace(v, rgb=np.asarray(photo(*ref.render(v.name, 192)))[:, :, :3].copy())
        for v in vs
    ]
    yield "control", pure, pure
    yield "hard", vs, pure
    rng = np.random.default_rng(731)
    for mode in ["soft", "noise", "gray", "shadow", "hue"]:
        changed = []
        for v, g in zip(vs, pure, strict=True):
            a = v.rgb.astype(float)
            b = g.rgb.astype(float)
            dye = a / np.maximum(b, 1)
            mask = abs(a - b).max(2) > 10
            if mode == "soft":
                dye = nd.gaussian_filter(dye, (0.8, 0.8, 0))
                a = b * dye
            if mode == "noise":
                a += rng.normal(0, 1.6, a.shape)
            if mode == "gray":
                a = b * dye.mean(2, keepdims=True)
            if mode == "shadow":
                a = b * np.where(mask, 0.55, 1.0)[:, :, None]
            if mode == "hue":
                a = b * np.where(mask[:, :, None], [1, 0.68, 0.38], [1, 1, 1])
            changed.append(replace(v, rgb=np.rint(a.clip(0, 255)).astype("uint8")))
        yield mode, changed, pure
    if tag == "stripe":
        yield "tritone", painted(ref), pure


def run(fn, path):
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["tag", "mode", "changed", "before", "after", "reason"])
        for tag in ["stripe", "rib", "orb", "panel", "spot"]:
            for mode, vs, pure in variations(tag):
                result, info = fn(vs)

                def mae(views):
                    return np.mean(
                        np.concatenate(
                            [
                                abs(v.rgb[v.mask].astype(float) - p.rgb[v.mask])
                                for v, p in zip(views, pure, strict=True)
                            ]
                        )
                    )

                w.writerow(
                    [
                        tag,
                        mode,
                        info["changed"],
                        mae(vs),
                        mae(result),
                        info.get("reason", ""),
                    ]
                )


if __name__ == "__main__":
    from viewsculpt.pigment import compact, separate

    run(compact, out / "compact.csv")
    run(separate, out / "stress.csv")
