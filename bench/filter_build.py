"""Optional second pass for paired ridges on an existing clay reconstruction."""

import json

import numpy as np
from body_build import verify
from curve_adjust import select
from curve_build import build, paths
from curve_fit import prepare_data
from curve_search import search
from curve_validate import validate_images
from edge_select import loss
from filter_seed import more
from filter_settle import settle
from lamp import lights
from lod_repair import decimate, fix

from viewsculpt import Mesh


def protect(mesh, parts, initial):
    from part_fit import shape
    from scipy.spatial import cKDTree

    v = mesh.vertices * 96
    lock = np.zeros(len(v), bool)
    for q in parts:
        center, Q = shape(q[:7], q[7], 192)
        u = v - center
        lock |= ((u @ np.linalg.inv(Q)) * u).sum(1) < 1.12**2
    for line, r in paths(initial, 192):
        lock |= cKDTree(line).query(v)[0] < r + 0.6
    return lock


def collect(folder, views):
    def read(p):
        path = folder / p
        return json.loads(path.read_text()) if path.exists() else {}

    params = read("features/parts/parts.json")
    initial = read("features/lines/curves.json").get("accepted", [])
    parts = params.get("parts", [])
    src = Mesh.load(
        next(
            p
            for p in [
                folder / "features/parts/reduced.glb",
                folder / "features/parts/full.glb",
                folder / "edge.glb",
            ]
            if p.exists()
        )
    )
    data = prepare_data(src, views)
    rows = []
    axis = np.median([r["center"] for r in initial]) if initial else None
    for c, p in more(src, views, parts, initial):
        if axis is not None and abs(c - axis) > 0.55:
            c = float(axis)
        rows.append(search(c, p, data))
    return dict(
        initial=initial,
        parts=parts + params.get("secondary", []),
        proposed=rows,
        accepted=select(rows, data),
    )


def supported(gain, local):
    return bool(
        np.isfinite(gain).all()
        and gain.sum() > 0
        and local.sum(1).min() > 0
        and local[:, 0].min() > 0
        and local[:, 1:].sum() > 0
    )


def connector(obj, views, rows, parts, dest, expected, light):
    from tempfile import TemporaryDirectory

    from filter_link import join, links

    before = loss(obj, views, light)
    best = obj
    best_gain = 0
    log = []
    for point, dx, h, r in links(rows, parts):
        for z in (0.0, -0.15, -0.30, 0.15):
            line = np.linspace(point + [0, 0, z], point + [dx, h + 0.65, z], 9)
            trial = dict(line=line[[0, -1]].tolist(), radius=r)
            log.append(trial)
            try:
                with TemporaryDirectory(dir=dest) as temp:
                    from pathlib import Path

                    p = Path(temp) / "trial.glb"
                    join(obj, line, r).save(p)
                    candidate = Mesh.load(p)
                    verify(candidate, expected)
                gain = before - loss(candidate, views, light)
                trial["gain"] = gain.tolist()
                if gain[0] > 15 and gain[1:].sum() > 10 and gain.sum() > best_gain:
                    best = candidate
                    best_gain = float(gain.sum())
                    chosen = len(log) - 1
            except (AssertionError, ValueError) as e:
                trial["rejected"] = str(e)
    return best, dict(trials=log, chosen=chosen if best_gain else None)


def process(path, views, folder, dest, expected):
    dest.mkdir()
    record = {}

    def finish(reason):
        record["status"] = reason
        (dest / "decision.json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
        print(dest, reason, flush=True)
        return dest / "ridges.glb" if reason == "accepted" else path

    try:
        record.update(collect(folder, views))
        rows = record["accepted"]
        if not rows:
            return finish("no corroborated pair")
        src = Mesh.load(path)
        obj = build(
            src,
            paths(rows, 192),
            192,
            0.2,
            1.3,
            locked=protect(src, record["parts"], record["initial"]),
        )
        if len(obj.faces) > 80000:
            obj = fix(decimate(obj, 80000))[0]
        obj.save(dest / "raw.glb")
        obj = Mesh.load(dest / "raw.glb")
        verify(obj, expected)
        new = settle(obj, views, rows, record["initial"], record["parts"], reach=24)
        new.save(dest / "ridges.glb")
        new = Mesh.load(dest / "ridges.glb")
        record["checks"] = verify(new, expected)
        light = lights(src, views)
        linked, record["connector"] = connector(
            new, views, rows, record["parts"], dest, expected, light
        )
        if linked is not new:
            linked.save(dest / "ridges.glb")
            new = Mesh.load(dest / "ridges.glb")
            record["checks"] = verify(new, expected)
        gain = loss(src, views, light) - loss(new, views, light)
        local = validate_images(src, new, rows, views)
        record.update(gain=gain.tolist(), local=local.tolist())
        if not supported(gain, local):
            return finish("weak image support")
        return finish("accepted")
    except (ValueError, AssertionError, np.linalg.LinAlgError) as e:
        return finish("rejected " + str(e)[:300])
