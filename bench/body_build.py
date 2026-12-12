"""Offline experiment for aligned clay views with a paired bulge and a lateral extension."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from body_caps import estimates, fit_pair
from body_field import field
from body_guard import accept, check
from body_lock import protect
from body_mirror import detect
from body_sweep import solve
from lod_repair import issues, validate

from viewsculpt import Mesh, prepare


def verify(m, expected=2):
    euler = validate(m, expected)
    bad, summary = issues(m)
    if len(bad):
        raise ValueError("Self-intersection")
    return dict(faces=len(m.faces), euler=euler, **summary)


def build(src, images, dest):
    dest.mkdir(parents=True, exist_ok=False)
    record = {}

    def save(status):
        record["status"] = status
        (dest / "report.json").write_text(json.dumps(record, indent=2))

    m = Mesh.load(src)
    record["input"] = verify(m, None)
    if record["input"]["euler"] != 2:
        return save("skipped: unsupported topology for body replacement")
    views = prepare(images, 192, aligned=True)
    info = detect(views)
    if info is None or info["lo"] < 104 or info["hi"] > 175:
        return save("skipped: no supported lower extension")
    record["info"] = info
    pair = next(estimates(m, views), None)
    if pair is None:
        return save("skipped: no paired bulges")
    params, geo, scores = fit_pair(m, views, pair)
    record.update(params=params.tolist(), scores=scores)
    if not all(
        any(
            k == name and n > 50 and err is not None and err < 5
            for k, total, n, err in scores
        )
        for name in ("left", "right", "front")
    ):
        return save("skipped: insufficient photometric support")
    curve = solve(views, info)
    curve[:, 3] = np.maximum(curve[:, 3], curve[-1, 3] * 0.84)
    record["sweep"] = curve.tolist()
    record["before"] = check(m, views, info)
    try:
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            path = Path(tmp) / "body.glb"
            result = field(
                m,
                info,
                0.95,
                geo=geo,
                style="open",
                mode="hybrid",
                cutoff=4,
                curve=curve,
                ball=1.5,
            )
            result.save(path)
            interim = Mesh.load(path)
            record["stage"] = verify(interim)
            if not accept(record["before"], check(interim, views, info)):
                return save("rejected: intermediate silhouettes")
            final = protect(
                interim, prepare(images, 384, aligned=True), geo, info, 0.78, 24
            )
            final.save(path)
            obj = Mesh.load(path)
            record["output"] = verify(obj)
            record["after"] = check(obj, views, info)
            if not accept(record["before"], record["after"]):
                return save("rejected: final silhouettes")
            path.rename(dest / "body.glb")
    except ValueError as e:
        save("rejected: " + str(e))
        raise
    save("verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "images", "dest"]:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    build(
        args.source,
        {
            k: args.images / (k + ".png")
            for k in ["front", "left", "back", "right", "top"]
        },
        args.dest,
    )
