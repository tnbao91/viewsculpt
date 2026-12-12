"""Inspect the displacement before CSG for a rejected fit, plus clean controls."""

import json

import numpy as np
import relief_patch
from lod_repair import issues
from relief_run import dest, folder

from viewsculpt import Mesh

root = dest.parent / "filter"


def raw(mode, tag, subset):
    d = json.loads((dest / "final" / mode / tag / "decision.json").read_text())[
        "attempts"
    ][0]
    m = Mesh.load(folder(mode, tag)[1] / "candidate.glb")
    result = []

    class Stop(Exception):
        pass

    def inspect(obj):
        result.append(obj)
        raise Stop

    old = relief_patch.fix
    relief_patch.fix = inspect
    try:
        relief_patch.compose(
            m,
            np.array(d["shell"]),
            np.array(d["parts"])[:subset],
            np.array(d["supports"]) if subset == 3 else [],
            margin=0.8,
            reach=0.6,
        )
    except Stop:
        pass
    finally:
        relief_patch.fix = old
    return m, result[0]


def diagnose(mode, tag, subset):
    m, x = raw(mode, tag, subset)
    z = x.vertices.astype("f").astype(float)
    idx, stats = issues(Mesh(z, m.faces))
    a, b, c = (m.vertices * 96)[m.faces.T]
    d, e, f = (z * 96)[m.faces.T]
    flips = (np.cross(b - a, c - a) * np.cross(e - d, f - d)).sum(1) <= 0
    centers = (a + b + c) / 3
    move = np.linalg.norm((x.vertices - m.vertices) * 96, axis=1)
    print(
        mode,
        tag,
        subset,
        stats,
        "flips",
        flips.sum(),
        "max",
        round(move.max(), 2),
        "bad zones",
        [
            (name, int(ok[idx].sum()))
            for name, ok in [
                (
                    "front middle",
                    (centers[:, 2] > 30)
                    & (abs(centers[:, 0] + 5) < 31)
                    & (centers[:, 1] > 8),
                ),
                ("rear", centers[:, 2] < 0),
                ("below", centers[:, 1] < 8),
            ]
        ],
        flush=True,
    )


if __name__ == "__main__":
    for item in [("drift", "otter"), ("side", "cub")]:
        for subset in [0, 2, 3]:
            diagnose(*item, subset)
