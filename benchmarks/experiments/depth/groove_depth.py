"""Ground truth probes. The cuts here never enter reconstruction."""

import csv

import numpy as np
from crease_cases import fixture as steps
from groove_cases import fixture, out
from groove_detect import Mesh, current, root
from sweep_probe import names, photo


def depths(mesh, view, vertical, rows, span):
    z = mesh.render(view, 192)[0]
    if vertical:
        z = z.T
    z = z[:, slice(*span)]
    lo, mid, hi = rows
    base = np.median(z[[lo, lo + 1, hi, hi + 1]], axis=0)
    bottom = np.median(z[mid - 1 : mid + 2], axis=0)
    return np.stack([base, bottom, base - bottom], axis=1)


cuts = [
    ("steps", "front", False, (136, 144, 151), (72, 140)),
    ("panel", "front", False, (106, 117, 127), (63, 134)),
    ("panel", "back", True, (112, 121, 130), (65, 119)),
    ("turned", "left", False, (112, 122, 130), (72, 126)),
    ("turned", "right", True, (106, 117, 127), (56, 128)),
    ("paint", "front", False, (106, 117, 127), (63, 134)),
    ("blank", "front", False, (106, 117, 127), (63, 134)),
    ("ramp", "front", False, (70, 81, 92), (69, 96)),
]


def main():
    with (out / "release/depths.csv").open("w") as h:
        w = csv.writer(h)
        w.writerow(["case", "camera", "model", "index", "surface", "bottom", "depth"])
        for t, k, v, rows, span in cuts:
            ref, _, _, old = current(t)
            new = Mesh.load(
                (root if t in ["steps", "ramp"] else out) / f"relief19-{t}.glb"
            )
            for version, m in [("ref", ref), ("18", old), ("19", new)]:
                d = depths(m, k, v, rows, span)
                assert np.isfinite(d).all()
                for i, x in enumerate(d, span[0]):
                    w.writerow([t, k, version, i, *x])
                print(t, k, version, np.round(np.median(d, axis=0), 3), flush=True)
            if t in ("steps", "panel") and k == "front":
                alternatives = (
                    [steps(t, i) for i in (6, 3, -5)]
                    if t == "steps"
                    else [fixture(t, i / 96) for i in (6.52, 8.52, 16.52)]
                )
                for alt in alternatives:
                    changes = [
                        np.any(
                            np.asarray(photo(*ref.render(a, 192)))
                            != np.asarray(photo(*alt.render(a, 192))),
                            axis=2,
                        ).sum()
                        for a in names
                    ]
                    print(
                        "alternative",
                        np.median(depths(alt, k, v, rows, span)[:, 2]),
                        np.array(changes),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
