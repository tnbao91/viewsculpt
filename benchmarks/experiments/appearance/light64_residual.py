"""Separate experiment. Test held-out shape of the cross-section lighting curve."""

from pathlib import Path

import light64_trial_panel as light64_panel
import numpy as np
from axis62_run import edge49_batch, score
from light64_cases import cases, images, root
from research_maps import predict

import viewsculpt.lighting_profile as lighting
from viewsculpt import Mesh, axes, prepare
from viewsculpt.contour import errors, project
from viewsculpt.correspondence import agreement
from viewsculpt.lighting_profile import library
from viewsculpt.multiview import topology
from viewsculpt.tracks import runs


def residual(vs, start, end):
    out = []
    for v in vs:
        if v.name == "top":
            continue
        a, b = start + (end - start) // 6, end - (end - start) // 6
        spans = runs(v.mask[::-1][(a + b) // 2])
        if len(spans) != 2:
            raise ValueError("irregular")
        for lo, hi in spans:
            if not 12 <= hi - lo <= 56:
                raise ValueError("width")
            signs, d, lib = library(hi - lo)
            patch = v.rgb[::-1][a:b, lo:hi].astype(float).mean(2)
            for train, test in (
                np.split(patch, [len(patch) // 2]),
                np.split(patch, [len(patch) // 2])[::-1],
            ):
                y = np.median(train, axis=0)
                if y.std() < 7:
                    raise ValueError("unlit")
                y -= y.mean()
                z = np.median(test, axis=0)
                z -= z.mean()
                if z.std() < 7:
                    raise ValueError("unlit")
                corr = lib @ y
                ids = np.array(
                    [np.argmax(corr - (signs != s) * 1e6) for s in (-1, 1, 0)]
                )
                err = np.linalg.norm(
                    z[None, :] - lib[ids] * corr[ids, None], axis=1
                ) / np.linalg.norm(z)
                out.append([*err, *d[ids[:2]]])
    data = np.array(out)
    q = data[:, :3].mean(0)
    idx = np.argmin(q)
    if (
        idx == 2
        or q[idx] > 0.32
        or q[idx] > 0.72 * min(q[2], q[1 - idx])
        or np.ptp(data[:, idx + 3]) > 2.5
    ):
        raise ValueError(f"weak held-out gain {q}")
    if (data[:, idx] > data[:, 1 - idx] + 0.04).any():
        raise ValueError("inconsistent cameras")
    return (
        float(np.median(data[:, idx + 3])),
        2 * idx - 1,
        (data[:, 0] - data[:, 1]).tolist(),
    )


if __name__ == "__main__":
    edge49_batch.install()
    lighting.profile = residual
    score.root = root / "research"
    light64_panel.root = score.root
    good = []
    for t in list(cases)[:10]:
        vs = prepare(images(t), 192, aligned=True)
        for v in vs:
            predict(v, None)
        p = score.root / t
        p.mkdir(exist_ok=True, parents=True)
        for a, b in [
            ("truth.glb", "truth.glb"),
            ("standard.glb", "final.glb"),
            ("standard-score.csv", "final-score.csv"),
        ]:
            if not (p / a).exists():
                (p / a).symlink_to(Path("../..") / t / b)
        try:
            info = {}
            obj = axes.fit(vs, info, occluded=True, photometric=True)
            assert topology(obj.vertices, obj.faces) == (1, 0)
            for _ in range(3):
                obj = project(obj, vs, steps=4, passes=6)
            print(
                t,
                info["width"],
                np.mean(info["score_gaps"]),
                [int(a.sum()) for a in errors(obj, vs)],
                agreement(Mesh.load(p / "standard.glb"), vs),
                agreement(obj, vs),
                flush=True,
            )
            obj.save(p / "final.glb")
            score.audit(t, "final")
            good.append((t, 37))
        except ValueError as exc:
            print(t, exc, flush=True)
    if good:
        light64_panel.show(good, "../release/residual.png", "final", 192)
