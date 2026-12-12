"""Unseen material layouts, mixed pigments, gradients and coincident depth edges."""

import csv
from dataclasses import replace

import numpy as np
from pigment_cases import fixture, names, out, photo, reference

from viewsculpt import prepare
from viewsculpt.images import ROT
from viewsculpt.pigment import separate


def cases():
    for tag in ("bimba", "fandisk", "cow", "panel"):
        m = fixture(tag) if tag == "panel" else reference(tag)
        clean = prepare({k: photo(*m.render(k, 192)) for k in names}, 192, aligned=True)
        y, x = np.indices((192, 192))
        coords = []
        for v in clean:
            d = m.render(v.name, 192)[0]
            u, h, w = (
                np.stack([x - 95.5, 95.5 - y, np.where(v.mask, d, 0)], 2)
                @ ROT[v.name]
                / 96
            ).transpose(2, 0, 1)
            coords.append((u, h, w))
        for mode in (
            "discs",
            "checker",
            "same-hue",
            "smooth",
            "dark",
            "low-saturation",
            "gradient-light",
            "edge",
        ):
            if mode == "edge" and tag != "panel":
                continue
            changed = []
            for v, (u, h, w) in zip(clean, coords, strict=True):
                a = v.rgb.astype(float)
                q = u + 0.23 * h - 0.17 * w
                if mode == "discs":
                    a[(u + 0.12) ** 2 + (h - 0.06) ** 2 < 0.19**2] *= [0.45, 0.89, 0.33]
                    a[(h + 0.30) ** 2 + (w - 0.11) ** 2 < 0.13**2] *= [0.68, 0.28, 0.85]
                if mode == "checker":
                    a[
                        ((np.floor(7 * u) + np.floor(7 * h) + np.floor(7 * w)) % 3) == 0
                    ] *= [0.95, 0.28, 0.60]
                if mode == "same-hue":
                    a[abs(q - 0.19) < 0.09] *= [0.9, 0.45, 0.18]
                    a[abs(q + 0.19) < 0.09] *= [0.39, 0.195, 0.078]
                if mode == "smooth":
                    a *= 1 - np.exp(-((q / 0.18) ** 2))[:, :, None] * [0.22, 0.67, 0.78]
                if mode == "dark":
                    a[abs(q) < 0.13] *= [0.10, 0.03, 0.05]
                if mode == "low-saturation":
                    a[abs(q) < 0.13] *= [0.48, 0.45, 0.43]
                if mode == "gradient-light":
                    a *= 1 - np.clip(1.3 * (h + 0.01), 0, 0.8)[:, :, None] * [
                        0.8,
                        0.45,
                        0.11,
                    ]
                if mode == "edge":
                    a[w > 0.315] *= [0.8, 0.3, 0.25]
                changed.append(replace(v, rgb=np.rint(a).astype("uint8")))
            yield tag, mode, changed, clean


if __name__ == "__main__":
    with (out / "challenge.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "mode", "method", "before", "after", "reason"])
        for tag, mode, vs, clean in cases():
            result, report = separate(vs)
            err = [
                np.mean(
                    np.concatenate(
                        [
                            abs(a.rgb[b.mask].astype(float) - b.rgb[b.mask])
                            for a, b in zip(views, clean, strict=True)
                        ]
                    )
                )
                for views in (vs, result)
            ]
            writer.writerow(
                [tag, mode, report.get("method", "-"), *err, report.get("reason", "")]
            )
