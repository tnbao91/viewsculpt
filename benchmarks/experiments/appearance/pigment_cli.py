import json
from contextlib import redirect_stdout

import numpy as np
from pigment_cases import Mesh, images, out, shape

import viewsculpt
from viewsculpt.cli import main

assert "/pigment-final/isolate/" in viewsculpt.__file__
pics = images(shape("orb"), "orb")
folder = out / "release/orb-input"
folder.mkdir(exist_ok=True)
for k, im in pics.items():
    im.save(folder / f"{k}.png")
p = out / "release/orb-cli.glb"
args = ["build", str(folder / "front.png")]
for k in ["left", "right", "back", "top"]:
    args.extend(["--" + k, str(folder / f"{k}.png")])
args.extend(
    ["--aligned", "--size", "192", "--fusion", "clay", "--relative-color", "-o", str(p)]
)
with (out / "cli.json").open("w") as f, redirect_stdout(f):
    main(args)
info = json.loads(p.with_suffix(".json").read_text())
assert info["relative_color"]["applied"]
a, b = [Mesh.load(x) for x in [p, out / "release/orb-unlit.glb"]]
print(
    info["relative_color"],
    np.array_equal(a.faces, b.faces),
    np.max(abs(a.vertices - b.vertices)),
    np.mean(abs(a.colors.astype(float) - b.colors)),
    flush=True,
)
