"""Reconstruct identical shifted PNGs through baseline and candidate wheels."""

import sys

import numpy as np
from freeform import Mesh, verify
from PIL import Image
from subpixel_probe import root, warp

import viewsculpt
from viewsculpt.cli import main

dest = root.parent / "subpixel/release"
cases = {
    "spot": {"left": (-1.25, 2.25)},
    "pig": {"left": (-1.5, 2.5)},
    "tortoise": {"top": (-1.5, 2.5)},
    "lean": dict(
        zip(
            ["front", "left", "right", "back", "top"],
            [(-1.68, 2.31), (3.32, -2.55), (2.75, 1.15), (-2.61, 1.21), (1.6, -1.14)],
            strict=True,
        )
    ),
}


def dataset(tag):
    return {
        k: warp(a, *cases[tag][k]) if k in cases[tag] else a
        for k, a in dict(np.load(root / f"{tag}.npz")).items()
    }


def run(tag, method):
    data = dataset(tag)
    assert (
        "/subpixel/" if method == "subpixel" else "/register/"
    ) + "final/isolate/" in viewsculpt.__file__
    path = dest / f"{tag}-{method}.glb"
    opts = dict(
        auto_align=method != "raw",
        aligned=True,
        size=192,
        fusion="clay",
        relative_color=tag == "spot",
    )
    if method == "subpixel":
        opts["subpixel"] = True
    print(tag, method, flush=True)
    if method == "auto":
        try:
            viewsculpt.register_views(viewsculpt.prepare(data, 192, aligned=True))
        except ValueError as e:
            print(tag, "rejected", e, flush=True)
            return run(tag, "raw")
    if tag == "pig" and method == "subpixel":
        folder = dest / tag
        folder.mkdir(exist_ok=True)
        for k, a in data.items():
            Image.fromarray(a).save(folder / f"{k}.png")
        args = ["build", str(folder / "front.png")]
        for k in ["left", "right", "top", "back"]:
            args += ["--" + k, str(folder / f"{k}.png")]
        main(
            [*args, "--subpixel", "--size", "192", "--fusion", "clay", "-o", str(path)]
        )
    else:
        result = viewsculpt.reconstruct(data, **opts)
        result.save(path)
    print(tag, verify(Mesh.load(path), None), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[2:]:
        run(tag, sys.argv[1])
