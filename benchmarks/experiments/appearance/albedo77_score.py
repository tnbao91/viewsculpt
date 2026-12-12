import sys

import numpy as np
from albedo77 import c, dst, root, tags
from albedo77_refs import cameras
from planes73_metrics import save
from scipy import ndimage as nd

from viewsculpt import Mesh, prepare
from viewsculpt.mesh import normals, raster

c.root = root.parent / "material71"


def assess(t, mode, source=None, gallery=False):
    p = root / t
    mesh = Mesh.load(p / (mode + ".glb"))
    v = mesh.vertices * 96
    if mode != "standard":
        ref = Mesh.load(p / "standard.glb")
        assert np.array_equal(ref.vertices, mesh.vertices) and np.array_equal(
            ref.faces, mesh.faces
        )
    N = normals(v, mesh.faces)
    rows = []
    for k, R in cameras():
        with np.load(root / (source or t) / (k + ".npz")) as data:
            rgb = data["rgb"].astype(float)
            z = data["z"]
            normal = data["N"]
        depth, out = raster(v @ R.T, mesh.faces, mesh.colors[:, :3].astype(float), 192)
        _, P = raster(v @ R.T, mesh.faces, N @ R.T, 192)
        P /= np.maximum(1e-7, np.linalg.norm(P, axis=2, keepdims=True))
        a, b = np.isfinite(depth), np.isfinite(z)
        ok = nd.binary_erosion(a & b, iterations=2)
        # L1-optimal scalar uses weighted median of target / current.
        values = out[ok].ravel()
        ratios = rgb[ok].ravel() / np.maximum(1e-8, values)
        order = np.argsort(ratios)
        weights = np.cumsum(values[order])
        scale = ratios[order[np.searchsorted(weights, weights[-1] / 2)]]

        diff = abs(rgb - out)

        def light(n):
            return 0.23 + 0.77 * np.maximum(0, n @ [0.69, -0.19, 0.69])

        relit = abs(rgb * light(normal)[..., None] - out * light(P)[..., None])
        if gallery:
            from PIL import Image

            def tile(col, mask):
                return (
                    np.where(mask[:, :, None], col, [15, 26, 39])
                    .clip(0, 255)
                    .astype("uint8")
                )

            folder = dst / t
            folder.mkdir(exist_ok=True)
            if mode == "standard":
                Image.fromarray(
                    np.vstack([tile(rgb, b), tile(rgb * light(normal)[..., None], b)])
                ).save(folder / (k + "-ref.png"))
            Image.fromarray(
                np.vstack([tile(out, a), tile(out * light(P)[..., None], a)])
            ).save(folder / (k + "-" + mode + ".png"))
        rows.append(
            dict(
                tag=t,
                mode=mode,
                view=k,
                input=k in c.names,
                mae=diff[ok].mean(),
                scaled=abs(rgb[ok] - out[ok] * scale).mean(),
                relit=relit[ok].mean(),
                depth=abs(depth[ok] - z[ok]).mean(),
                iou=(a & b).sum() / (a | b).sum(),
            )
        )
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    allrows = []
    for t in tags:
        p = root / t
        if mode == "trial":
            from viewsculpt.albedo import solve

            m = Mesh.load(p / "standard.glb")
            colors, r = solve(
                m.vertices * 96, m.faces, prepare(c.images(t), 192, aligned=True)
            )
            print(t, r, flush=True)
            Mesh(m.vertices, m.faces, colors).save(p / "trial.glb", unlit=True)
        rows = assess(t, mode)
        allrows += rows
        print(
            t,
            np.round(
                np.mean(
                    [
                        [r[k] for k in ["mae", "scaled", "relit", "depth", "iou"]]
                        for r in rows[5:]
                    ],
                    0,
                ),
                3,
            ),
            flush=True,
        )
    save(dst / (mode + ".csv"), allrows)
