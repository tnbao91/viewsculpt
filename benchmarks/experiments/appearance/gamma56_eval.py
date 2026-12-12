"""Compare transfer hypotheses with fixed geometry, exposure and azimuth."""

import csv
import sys

import numpy as np
from depth55 import names, root
from edge49_review import save
from gamma56_probe import encode
from PIL import Image

from viewsculpt import prepare
from viewsculpt.shadow_depth import fit, infer, response


def inputs(path, mode):
    images = {}
    for k in names:
        img = np.array(Image.open(path / f"{k}.png"))
        img[:, :, :3] = encode(img[:, :, :3], mode)
        images[k] = img
    return images


def evaluate(folder):
    rows = []
    for item in csv.DictReader((folder / "truth.csv").open()):
        for mode in ["1", "srgb", "2.2", "1.8"]:
            vs = prepare(inputs(folder / item["id"], mode), 192, aligned=True)
            v = vs[0]
            for method in ["linear", "auto", "srgb", "gamma22", "known"]:
                row = dict(
                    **item,
                    mode=mode,
                    method=method,
                    chosen="",
                    residual="",
                    est="",
                    counted="",
                    status="ok",
                )
                try:
                    g, info = response(
                        v.rgb.mean(2),
                        v.mask,
                        (mode if mode == "srgb" else float(mode))
                        if method == "known"
                        else method,
                    )
                    row["chosen"] = info["transfer"]
                    row["residual"] = info.get("response_residual", "")
                    row["est"] = infer(g, v.mask)[0]
                    row["counted"] = len(fit(vs, None if method == "linear" else g)[1])
                except (ValueError, IndexError) as e:
                    row["status"] = str(e)
                rows.append(row)
    save(folder / "eval.csv", rows)
    return rows


def stats(rows):
    for mode in ["1", "srgb", "2.2", "1.8"]:
        for method in ["linear", "auto", "srgb", "gamma22", "known"]:
            sub = [r for r in rows if r["mode"] == mode and r["method"] == method]
            err = [
                abs(float(r["est"]) - float(r["depth"])) for r in sub if r["est"] != ""
            ]
            accepted = [r for r in sub if r["status"] == "ok"]
            print(
                mode,
                method,
                "chosen linear/srgb",
                *[sum(r["chosen"] == k for r in sub) for k in ["linear", "srgb"]],
                "floor",
                len(err),
                round(np.mean(err), 3),
                "fit",
                len(accepted),
                "wrong",
                [
                    (r["id"], r["counted"])
                    for r in accepted
                    if int(r["counted"]) != int(r["count"])
                ],
            )


if __name__ == "__main__":
    stats(evaluate(root.parent / "gamma56" / sys.argv[1]))
