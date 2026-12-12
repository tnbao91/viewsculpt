"""Apply only the new final pass to preexisting controls."""

import csv
import json
import sys

import numpy as np
from arch_cases import case
from freeform import Mesh, review, samples, verify
from hermite_cases import out

from viewsculpt.normal_fit import refine

with (out / "release/replay.csv").open("w") as file:
    writer = csv.writer(file)
    writer.writerow(
        [
            "case",
            "selected",
            "mirror",
            "before",
            "after",
            "delta_iou",
            "delta_depth",
            "delta_normal_deg",
            "delta_corr",
            "delta_detail",
        ]
    )
    for tag in sys.argv[1:]:
        ref, vs, old = case(tag)
        try:
            obj, info = refine(old, vs)
        except (ValueError, np.linalg.LinAlgError) as exc:
            obj, info = old, dict(selected=False, reason=str(exc))
        if info["selected"]:
            obj.save(out / f"replay-{tag}.glb")
            obj = Mesh.load(out / f"replay-{tag}.glb")
            info.update(verify(obj, None))
            assert np.array_equal(obj.faces, old.faces)
            refs = dict(samples(ref))
            delta = review(obj, refs) - review(old, refs)
        else:
            assert obj is old
            delta = np.zeros(5)
        (out / f"replay-{tag}.json").write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )
        writer.writerow(
            [
                tag,
                info["selected"],
                info.get("mirror"),
                info.get("before"),
                info.get("after"),
                *delta,
            ]
        )
        file.flush()
        print(tag, info["selected"], np.round(delta, 6), flush=True)
