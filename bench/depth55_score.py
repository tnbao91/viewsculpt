"""Audit GLB surfaces with no geometry reference available to the fitting stage."""

import time

import numpy as np
from body_build import verify
from depth55 import names, root
from depth55_cast import folder, images, tags
from edge49_review import save
from transfer_review import samples

from viewsculpt import Mesh, prepare
from viewsculpt.keybed import errors
from viewsculpt.metrics import score
from viewsculpt.partition import carve
from viewsculpt.shadow_depth import fit, rebuild


def run(t, deep=False):
    path = folder / t
    out = path / "shell" if deep == "shell" else (path / "deep" if deep else path)
    out.mkdir(exist_ok=True)
    vs = prepare(images(t), 192, aligned=True)
    m = Mesh.load(path / "base.glb")
    try:
        box, parts, lip, depth, h = fit(vs)
        bottom = None
        if deep:
            a, b, c, d = box
            back = -m.render("back", 192)[0][:, ::-1][c - 4 : d + 4, a - 4 : b + 4]
            bottom = float(np.max(back) + 5)
        trial = (
            rebuild(vs, box, parts, lip, depth, h)
            if deep == "shell"
            else carve(m, vs[0], box, parts, lip, depth, h, fill_bottom=bottom)
        )
        trial.save(out / "candidate.glb")
        trial = Mesh.load(out / "candidate.glb")
        verify(trial)
        if any((b & ~a).any() for a, b in zip(errors(m, vs), errors(trial, vs))):
            raise ValueError("added silhouette pixels")
        trial.save(out / "selected.glb")
        status = "selected"
    except (IndexError, ValueError) as exc:
        trial = m
        status = str(exc)
    print(t, status, flush=True)
    tag, gap = t.split("-")
    ref = Mesh.load(root / tag / f"gap{gap}.glb")
    gt = dict(samples(ref))
    rows = []
    for stage, obj in [("base", m), ("test", trial)]:
        vals = [score(gt[k], p) for k, p in samples(obj) if k not in names]
        z = obj.render("front", 192)[0]
        floor = np.median(z[72:112, 58:72])
        row = dict(
            tag=t,
            stage=stage,
            status=status,
            floor=floor,
            truth=np.median(gt["front"][0][72:112, 58:72]),
            depth=np.mean([r["depth_mae"] for r in vals]),
            normal=np.mean([r["normal_deg"] for r in vals]),
            mask=sum(e.sum() for e in errors(obj, vs)),
        )
        print(
            t,
            stage,
            np.round(
                [floor, row["truth"], row["depth"], row["normal"], row["mask"]], 3
            ),
            flush=True,
        )
        rows.append(row)
    save(out / "scores.csv", rows)
    return rows


if __name__ == "__main__":
    import sys

    deep = "shell" if "shell" in sys.argv else "deep" in sys.argv
    pending = tags.copy()
    rows = []
    end = time.monotonic() + 840
    while pending:
        for t in pending[:]:
            if (folder / t / "base.json").exists():
                rows += run(t, deep)
                pending.remove(t)
        if time.monotonic() > end:
            raise TimeoutError(pending)
        time.sleep(2)
    save(
        root
        / ("shell.csv" if deep == "shell" else ("deep.csv" if deep else "cast.csv")),
        rows,
    )
