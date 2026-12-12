"""Trial localized visual hull extension for long missing extremities."""

import numpy as np
import trimesh
from material71_cases import Mesh, images, root, score, viewsculpt
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from viewsculpt.multiview import topology
from viewsculpt.surface import conflicts


def extend(m, views):
    n = len(views[0].mask)
    masks = {v.name: v.mask for v in views}
    a = masks["front"] & masks["back"][:, ::-1]
    b = masks["left"] & masks["right"][:, ::-1]
    c = masks["top"]

    def residual(k, mask):
        return mask * nd.distance_transform_edt(~np.isfinite(m.render(k, n)[0]))

    x, y, z = [
        residual(k, mask) for k, mask in zip(("front", "left", "top"), (a, b, c))
    ]
    hull = a[:, None, :] & b[:, :, None] & c[None, :, :]
    seed = hull & (
        ((x > 1)[:, None, :].astype("u1") + (y > 1)[:, :, None] + (z > 1)[None, :, :])
        >= 2
    )
    lab, num = nd.label(seed, np.ones((3, 3, 3)))
    for i, sl in enumerate(nd.find_objects(lab), 1):
        if max(s.stop - s.start for s in sl) < 8:
            continue
        pts = np.argwhere(lab[sl] == i) + [s.start for s in sl]
        if len(pts) < 25:
            continue
        print("seed", len(pts), np.ptp(pts, 0), flush=True)
        lo = pts.min(0) - 10
        dims = np.ptp(pts, 0) + 21
        block = np.zeros(dims, bool)
        block[tuple((pts - lo).T)] = True
        clip = tuple(
            slice(max(0, k), min(k + length, n)) for k, length in zip(lo, dims)
        )
        valid = np.zeros_like(block)
        valid[tuple(slice(s.start - k, s.stop - k) for s, k in zip(clip, lo))] = hull[
            clip
        ]
        # Detect narrow, straight protrusions from the initially unoccluded end.
        rows = np.unique(pts[:, 0])
        narrow = []
        for r in rows:
            layer = np.argwhere(hull[r, :, pts[:, 2].min() : pts[:, 2].max() + 1]) + [
                0,
                pts[:, 2].min(),
            ]
            if np.ptp(layer, axis=0).max() > 7:
                break
            narrow.append([r, *layer.mean(0)])
        if len(narrow) >= 9 and len(rows) >= 3 * len(narrow):
            q = np.array(narrow)
            slope, offset = np.polyfit(q[:, 0], q[:, 1:], 1)
            if np.max(abs(q[:, 1:] - (q[:, 0, None] * slope + offset))) > 0.9:
                continue
            # Constrain the extrapolation to terminate on the observed surface.
            vert = m.vertices[:, [1, 2, 0]] * [-n / 2, n / 2, n / 2] + (n - 1) / 2
            idx = (vert[:, 0] >= rows[-1] - 3) & (
                abs(vert[:, 2] - q[:, 2].mean()) < 1.5
            )
            endpoint = vert[idx]
            if not len(endpoint):
                continue
            predicted = endpoint[:, 0, None] * slope + offset
            cost = (
                np.sum((endpoint[:, 1:] - predicted) ** 2, 1)
                + 0.15 * (endpoint[:, 0] - rows[-1]) ** 2
            )
            anchor = endpoint[np.argmin(cost)]
            if cost.min() > 1600:
                continue
            print("anchor", anchor)
            slope = (anchor[1:] - q[:, 1:].mean(0)) / (anchor[0] - q[:, 0].mean())
            offset = q[:, 1:].mean(0) - slope * q[:, 0].mean()
            print("line", slope, offset, flush=True)
            dims = np.maximum(dims, (anchor - lo).astype(int) + 12)
            clip = tuple(
                slice(max(0, k), min(k + length, n)) for k, length in zip(lo, dims)
            )
            valid = np.zeros(dims, bool)
            valid[tuple(slice(s.start - k, s.stop - k) for s, k in zip(clip, lo))] = (
                hull[clip]
            )
            r, z0, x0 = np.ogrid[tuple(slice(i, i + j) for i, j in zip(lo, dims))]
            dz = z0 - (slope[0] * r + offset[0])
            dx = x0 - (slope[1] * r + offset[1])
            dist = (
                dx**2
                + dz**2
                - (dx * slope[1] + dz * slope[0]) ** 2 / (1 + slope @ slope)
            )
            radius = (np.ptp(pts, axis=0).min() + 1) * 0.5
            valid &= dist <= radius**2
            block = valid & (r <= anchor[0] + 3)
        for steps in (4, 8):
            mask = nd.binary_dilation(block, iterations=steps, mask=valid)
            verts, faces, *_ = marching_cubes(
                nd.gaussian_filter(mask.astype("f"), 0.6), 0.43
            )
            verts = (verts + lo - (n - 1) / 2)[:, [2, 0, 1]] * [1, -1, 1] * 2 / n
            tip = trimesh.Trimesh(verts, faces, process=False)
            if tip.volume < 0:
                tip.invert()
            if not tip.is_volume:
                continue
            trial = trimesh.boolean.union(
                [trimesh.Trimesh(m.vertices, m.faces, process=False), tip],
                engine="manifold",
            )
            v, f = trial.vertices, trial.faces
            print(
                "union",
                steps,
                trial.is_volume,
                trial.body_count,
                trial.euler_number,
                tip.body_count,
                tip.euler_number,
                flush=True,
            )
            if not trial.is_volume or topology(v, f) != topology(m.vertices, m.faces):
                continue
            if len(conflicts(np.array(v), np.array(f))[0]):
                continue
            t = Mesh(np.array(v), np.array(f))

            def errs(obj):
                return np.array(
                    [
                        np.count_nonzero(np.isfinite(obj.render(q.name, n)[0]) ^ q.mask)
                        for q in views
                    ]
                )

            before, after = errs(m), errs(t)
            print(steps, after - before, flush=True)
            if np.all(after <= before) and np.sum(before - after) > 12:
                m = t
                break
    return m


if __name__ == "__main__":
    import sys

    score.root = root
    for t in sys.argv[1:]:
        v = viewsculpt.prepare(images(t), 192, aligned=True)
        m = Mesh.load(root / t / "final.glb")
        print(t, flush=True)
        b = extend(m, v)
        if b is not m:
            b.save(root / t / "extension.glb")
            score.audit(t, "extension")
