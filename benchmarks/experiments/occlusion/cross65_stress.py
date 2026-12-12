"""Measure seam sign robustness with unseen dimensions and appearance changes."""

import csv
from collections import Counter

import numpy as np
from axis62_holdout import cases, make
from cross65_cases import root
from cues63_lighting import Mesh, View, names
from scipy.ndimage import gaussian_filter

from viewsculpt.axes import plane
from viewsculpt.lighting_profile import profile as split

rng = np.random.default_rng(7314)
counts = Counter()
with (root / "release/profile.csv").open("w") as f:
    wr = csv.writer(f)
    wr.writerow(
        ["radius", "width", "yaw", "sign", "appearance", "signed_result", "reason"]
    )
    for r, w in [(46, 5), (57, 7), (48, 7)]:
        for yaw in [31, 33, 35, 37, 39, 41]:
            cases["stress"] = (4, yaw, 0, r, r, w, 0.0)
            m = make("stress")
            for sign in [1, -1]:
                obj = (
                    m
                    if sign == 1
                    else Mesh(m.vertices * [-1, 1, 1], m.faces[:, ::-1].copy())
                )
                frames = [(k, *obj.render(k, 192)) for k in names]
                for mode in ("clear", "noise", "blur", "wood", "diffuse"):
                    vs = []
                    for k, z, n in frames:
                        mask = np.isfinite(z)
                        light = np.array(
                            [
                                rng.uniform(-0.68, 0.68),
                                rng.uniform(0.1, 0.7),
                                rng.uniform(0.3, 0.85),
                            ]
                        )
                        light /= np.linalg.norm(light)
                        rgb = 55 + 175 * np.clip(n @ light, 0, 1)
                        rgb[~mask] = 230
                        if mode == "noise":
                            rgb += rng.normal(0, 7, rgb.shape)
                        if mode == "blur":
                            rgb = gaussian_filter(rgb, 1.1)
                        if mode == "wood":
                            i, j = np.indices(rgb.shape)
                            rgb *= 1 + 0.27 * np.sin(
                                0.82 * j + 0.07 * i + np.sin(0.19 * i)
                            )
                        if mode == "diffuse":
                            rgb[:] = 145
                        vs.append(
                            View(
                                k,
                                np.repeat(
                                    np.clip(rgb, 0, 255).astype("uint8")[:, :, None],
                                    3,
                                    2,
                                ),
                                mask,
                            )
                        )
                    mask = vs[0].mask[::-1]
                    p = plane(mask)
                    try:
                        if not p:
                            raise ValueError("plane")
                        _, a, b, h = p
                        start = np.argmax(mask.any(1))
                        end = int(min(a * np.flatnonzero(mask.any(0)) + b - h))
                        _, pred, _ = split(vs, start, end)
                        value = int(pred * sign)
                        reason = ""
                    except ValueError as exc:
                        value = 0
                        reason = str(exc)
                    counts[mode, value] += 1
                    wr.writerow([r, w, yaw, sign, mode, value, reason])
print(counts)
