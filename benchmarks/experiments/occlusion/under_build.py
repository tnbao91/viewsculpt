"""Optional near-ground correction for a single aligned clay figure with two feet."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from body_build import verify
from lamp import lights
from model_audit import names
from paint_guard import inspect
from review_glb import compare_masks
from under_box import calibrate_box
from under_light import refine
from under_profile import fit
from under_reflect import reflect
from under_select import accept, stats
from under_solid import insert

from viewsculpt import Mesh, prepare


def symmetric(m, p):
    d = m.render("bottom", 192)[0]
    rows, cols = np.where(d > p["floor"] - 5)
    mid = np.mean(p["x"])
    first, second = [191 - rows[mask] for mask in (cols < mid, cols >= mid)]
    if min(len(first), len(second)) < 70:
        return False
    return bool(
        0.83 < len(first) / len(second) < 1.2
        and abs(np.median(first) - np.median(second)) <= 2.5
        and max(abs(np.median(r) - p["z"]) for r in (first, second)) < 5
    )


def process(path, views, folder):
    folder.mkdir(exist_ok=False, parents=True)
    m = Mesh.load(path)
    record = {"source": verify(m, None)}

    def finish(status, result=path):
        record["status"] = status
        if status == "accepted":
            record["sole_evidence"] = (
                "Inferred from visible contours and shading. No bottom view supplied."
            )
        (folder / "decision.json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
        print("ground", status, flush=True)
        return result

    p = fit(views)
    if not p or not symmetric(m, p):
        return finish("skipped: no matched paired support")
    if any(row["reason"] for row in inspect(m, views).values()):
        return finish("skipped: clay check")
    q, scores = refine(m, views, p)
    record.update(seed=p, fit=q, observations=scores)
    strong = accept(q, scores)
    if strong and q["flat"]:
        q = calibrate_box(q, views)
        if not q:
            return finish("skipped: ambiguous upper edge")
        record["box"] = q
    light = lights(m, views)
    before = stats(m, views, light)
    record["before"] = before
    try:
        if strong:
            record["method"] = "rounded box" if q["flat"] else "ellipsoid"
            new = insert(m, q, views, shrink=1.0, relax=0 if q["flat"] else 2)
        elif (
            p["flat"]
            and p["samples"] >= 7
            and all(s[2] > 80 and s[4] > 0.24 for s in scores)
        ):
            record["method"] = "local reflection"
            new = reflect(m, q, views, relax=40, mode="mean")
        else:
            return finish("skipped: insufficient cross-view agreement")
        with TemporaryDirectory(dir=folder) as work:
            tmp = Path(work) / "feet.glb"
            new.save(tmp)
            out = Mesh.load(tmp)
            record["output"] = verify(out, record["source"]["euler"])
            after = stats(out, views, light)
            record["after"] = after
            if sum(after["loss"]) > sum(before["loss"]) * 1.01:
                return finish("rejected: image error")
            if min(np.subtract(after["masks"], before["masks"])) < -0.003:
                return finish("rejected: input mask")
            for view in views:
                hit = np.isfinite(out.render(view.name, 192)[0])
                if any(
                    g["filled_fraction"] > 0.5
                    for g in compare_masks(view.mask, hit)["gaps"]
                ):
                    return finish("rejected: gap")
            final = folder / "feet.glb"
            tmp.rename(final)
        return finish("accepted", final)
    except ValueError as exc:
        return finish("rejected: " + str(exc)[:300])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "images", "output"]:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    views = prepare({k: args.images / (k + ".png") for k in names}, 192, aligned=True)
    process(args.source, views, args.output)
