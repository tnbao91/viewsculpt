"""End-to-end comparison, using the installed wheel and no reference depth."""

import json
import sys

import numpy as np
from freeform import Mesh, verify
from hermite_cases import out
from PIL import Image
from register_cases import root, shifted

import viewsculpt
from viewsculpt import prepare, register_views
from viewsculpt.cli import main

cases = {
    "pig": {"left": (0, 2)},
    "spot": {"top": (4, -5), "left": (1, 5)},
    "lean": {
        "front": (2, -5),
        "back": (1, -3),
        "top": (-3, 2),
        "left": (-2, 4),
        "right": (-1, 6),
    },
    "tortoise": {
        "front": (-3, 5),
        "back": (1, 1),
        "top": (6, -4),
        "left": (4, -2),
        "right": (-7, 6),
    },
}


def run(tag):
    assert "/register/final/isolate/" in viewsculpt.__file__
    data = dict(np.load(root / f"{tag}.npz"))
    delta = cases[tag]
    shifted_data = shifted(data, delta)
    vs, info = register_views(prepare(shifted_data, 192, aligned=True))
    print(tag, delta, info, flush=True)
    target = root / "release" / f"{tag}.glb"
    if tag == "pig":
        folder = root / "release" / "pig"
        folder.mkdir(exist_ok=True)
        for k, a in shifted_data.items():
            Image.fromarray(a).save(folder / f"{k}.png")
        args = ["build", str(folder / "front.png")]
        for k in ("left", "right", "back", "top"):
            args.extend(["--" + k, str(folder / f"{k}.png")])
        main(
            [
                *args,
                "--auto-align",
                "--size",
                "192",
                "--fusion",
                "clay",
                "-o",
                str(target),
            ]
        )
    else:
        result = viewsculpt.reconstruct(
            shifted_data,
            auto_align=True,
            size=192,
            fusion="clay",
            relative_color=tag == "spot",
        )
        result.save(target)
    obj = Mesh.load(target)
    assert json.loads(target.with_suffix(".json").read_text())["registration"] == info
    base = Mesh.load(
        (out.parent / "arches" if tag == "tortoise" else out) / f"hermite-{tag}.glb"
    )
    same = all(
        np.array_equal(getattr(obj, attr), getattr(base, attr))
        for attr in ("vertices", "faces", "colors")
    )
    print(tag, verify(obj, None), "same", same, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
