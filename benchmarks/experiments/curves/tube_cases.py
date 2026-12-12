"""Thin curved solids. Only diffuse RGBA views enter reconstruction."""

import sys

import numpy as np
import trimesh
from arch_fixture import pics
from fixtures import ROOT
from freeform import Mesh, review, samples, verify
from scipy.spatial.transform import Rotation

import viewsculpt
from audit import plot

root = ROOT / "audit/tubes"
dest = root / "release"
tags = ["tilt", "curl", "double", "oval", "edge", "wide"]


def ref(tag):
    if tag == "double":
        parts = []
        for sign in [-1, 1]:
            t = trimesh.creation.torus(
                major_radius=0.33,
                minor_radius=0.09,
                major_sections=112,
                minor_sections=40,
            )
            t.apply_translation([0.38 * sign, 0, 0])
            parts.append(t)
        t = trimesh.boolean.union(parts, engine="manifold")
        angles = [17, 29, 9]
    else:
        angles, sx, sy, r, bend = {
            "tilt": ([28, 39, 14], 1, 1, 0.116, 0),
            "curl": ([15, 33, 21], 1, 0.81, 0.084, 0.19),
            "oval": ([51, -27, 19], 1.13, 0.72, 0.12, 0),
            "edge": ([0, 0, 0], 1, 0.79, 0.085, 0),
            "wide": ([30, -42, -8], 1, 0.91, 0.22, 0),
        }[tag]
        t = trimesh.creation.torus(
            major_radius=0.61, minor_radius=r, major_sections=224, minor_sections=72
        )
        a = np.arctan2(t.vertices[:, 1], t.vertices[:, 0])
        t.vertices[:, 0] += 0.61 * (sx - 1) * np.cos(a)
        t.vertices[:, 1] += 0.61 * (sy - 1) * np.sin(a)
        t.vertices[:, 2] += bend * np.sin(2 * a)
    return Mesh(
        Rotation.from_euler("xyz", angles, degrees=True).apply(t.vertices),
        np.array(t.faces),
    )


def run(tag, method):
    obj = ref(tag)
    print(tag, verify(obj, None), flush=True)
    if method == "preview":
        plot(
            "tubes/" + tag + ".png",
            {"Reference": obj},
            ["front", "left", "top", 37, -45],
        )
        return
    print(viewsculpt.__file__, flush=True)
    try:
        r = viewsculpt.reconstruct(
            pics(obj),
            size=192,
            aligned=True,
            fusion="sweep" if method == "cpu" else "clay",
        )
        m = Mesh.load(r.save(dest / f"{method}-{tag}.glb"))
        print(
            tag,
            r.report.get("initialization", method),
            verify(m, None),
            review(m, dict(samples(obj))),
            flush=True,
        )
        plot(
            f"tubes/release/{method}-{tag}.png",
            {"Reference": obj, method: m},
            ["front", "left", "top", 37, -45],
            True,
        )
    except ValueError as exc:
        print(tag, "failed", exc, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[2:] or tags:
        run(tag, sys.argv[1])
