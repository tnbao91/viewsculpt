"""Otter target component masks for novel camera scoring only."""

import numpy as np
import trimesh
from oblique_audit import angles
from transfer_review import yaws
from warp_review import load, save

from viewsculpt.mesh import normals, render, rotation


def cameras():
    for yaw, pitch in [*angles, *[(y, 0) for y in yaws]]:
        p = np.deg2rad(pitch)
        yield (
            yaw,
            pitch,
            np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
            @ rotation(yaw),
        )


def run():
    models = load("drift/otter")
    gt = models["Target"]
    t = trimesh.Trimesh(gt.vertices, gt.faces, process=False)
    parts = trimesh.graph.connected_components(
        t.face_adjacency, nodes=np.arange(len(t.faces))
    )
    buckets = {len(p): p for p in parts}
    y, x = np.indices((384, 384))
    rows = []
    for yaw, pitch, R in cameras():

        def draw(m, f=None, R=R):
            return render(
                m.vertices * 192,
                m.faces if f is None else f,
                R,
                384,
                normals(m.vertices, m.faces),
            )

        z, n = draw(gt)
        xyz = (
            np.stack([x - 191.5, 191.5 - y, np.where(np.isfinite(z), z, 0)], 2)
            @ R
            * 0.5
        )
        u, v, w = xyz.transpose(2, 0, 1)

        def visible(count, z=z, draw=draw):
            d = draw(gt, gt.faces[buckets[count]])[0]
            return np.isfinite(d) & (d >= z - 1e-5)

        head = visible(145208)
        regions = {
            "cheeks": head & (w > 28) & (v >= 12) & (v < 36) & (abs(u + 5) > 14),
            "chin": head & (w > 22) & (v < 12),
            "head": head,
            "body": visible(83248),
            "tail": visible(5118),
        }
        for name, m in list(models.items())[1:]:
            d, p = draw(m)
            for part, mask in regions.items():
                good = mask & np.isfinite(d)
                if not good.any():
                    continue
                err = np.rad2deg(np.arccos(np.clip((p[good] * n[good]).sum(1), -1, 1)))
                rows.append(
                    dict(
                        yaw=yaw,
                        pitch=pitch,
                        method=name,
                        region=part,
                        area=int(mask.sum()),
                        hits=int(good.sum()),
                        normal=err.mean(),
                        depth=abs(z[good] - d[good]).mean() * 0.5,
                    )
                )
    save(rows, "regions.csv")
    for part in regions:
        for method in ["Prior", "Warp"]:
            items = [r for r in rows if r["region"] == part and r["method"] == method]
            print(
                part,
                method,
                len(items),
                np.average(
                    [[r["normal"], r["depth"]] for r in items],
                    axis=0,
                    weights=[r["hits"] for r in items],
                ).round(4),
            )


if __name__ == "__main__":
    run()
