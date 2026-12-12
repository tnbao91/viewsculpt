"""Use target component masks only for evaluation after reopening GLBs."""

import csv

import numpy as np
import trimesh
from filter_join import stats
from filter_probe import root
from filter_trial import review
from lamp_data import truth
from relief_probe import inputs
from relief_score import board
from signal_audit import detail
from transfer_review import samples

from audit import plot
from viewsculpt import Mesh


def evaluate(models):
    gt = models["Target"]
    t = trimesh.Trimesh(gt.vertices, gt.faces, process=False)
    groups = {}
    for a in trimesh.graph.connected_components(
        t.face_adjacency, nodes=np.arange(len(t.faces))
    ):
        x, y, z = t.triangles[a].mean((0, 1))
        if len(a) == 640:
            key = (
                "connector"
                if y > 0.3
                else ("upper" if y > 0.25 else "lower")
                if abs(x) > 0.2
                else "mouth"
            )
        elif len(a) == 1656 and y > 0.39:
            key = "eyes"
        elif len(a) == 1656 and z > 0.56:
            key = "nose"
        else:
            continue
        groups.setdefault(key, []).append(a)
    rows = []
    for angle in ["front", 18, -18, 37, -40, 52, -52, 63, -63]:
        obs = {k: m.render(angle, 384) for k, m in models.items()}
        z, n = obs["Target"]
        for name, components in groups.items():
            d = Mesh(gt.vertices, gt.faces[np.concatenate(components)]).render(
                angle, 384
            )[0]
            mask = np.isfinite(d) & (d >= z - 1e-5)
            for k, (p, q) in obs.items():
                if k == "Target":
                    continue
                valid = mask & np.isfinite(p)
                if not valid.any():
                    continue
                err = np.rad2deg(
                    np.arccos(np.clip((n[valid] * q[valid]).sum(1), -1, 1))
                )
                rows.append(
                    dict(
                        model=k,
                        angle=angle,
                        part=name,
                        pixels=int(mask.sum()),
                        covered=int(valid.sum()),
                        normal=float(err.mean()),
                        depth=float(abs(z[valid] - p[valid]).mean() / 2),
                    )
                )
    with (root / "regions.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    refs = dict(samples(gt))
    for k, m in list(models.items())[1:]:
        print(k, review(m, refs).round(6), stats(m))
        print(
            "held out lines",
            np.mean(
                [
                    detail(m.render(a, 384), 384, a)["line_corr"]
                    for a in [18, -18, 37, -40, 52, -52, 63, -63]
                ]
            ),
        )
        for name in groups:
            part = [
                r
                for r in rows
                if r["model"] == k and r["part"] == name and r["angle"] != "front"
            ]
            print(name, np.mean([[r["normal"], r["depth"]] for r in part], 0).round(3))


if __name__ == "__main__":
    models = {
        "Target": truth("otter"),
        "Prior": inputs("otter", "drift", "candidate")[0],
        "Ridges": Mesh.load(root / "final/candidate.glb"),
    }
    board(models, root / "comparison.png", (-5, 33, 44), (0, 38, -55))
    plot(
        "filter/masks.png",
        models,
        ["front", "left", "back", "right", "top", 37, -40],
        errors=True,
    )
    models["Unlocked"] = Mesh.load(root / "replay/candidate.glb")
    models["NoLink"] = Mesh.load(root / "lock/ridges.glb")
    evaluate(models)
