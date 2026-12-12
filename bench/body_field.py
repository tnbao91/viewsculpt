"""Reconstruct the obscured half of a localized band using a reflected occupancy field."""

import manifold3d as md
import numpy as np
from body_mirror import ramp
from body_probe import grid
from lod_repair import decimate, fix
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from viewsculpt import Mesh


def native(m):
    return md.Manifold(
        md.Mesh(np.asarray(m.vertices, dtype="f"), np.asarray(m.faces, dtype=np.uint32))
    )


def shell(m):
    if m.status() != md.Error.NoError:
        raise ValueError(m.status())
    t = m.to_mesh()
    return Mesh(
        np.array(t.vert_properties[:, :3], dtype=float),
        np.array(t.tri_verts, dtype="i"),
    )


def field(
    obj,
    info,
    sigma=1.0,
    cutoff=0,
    mode="reflect",
    scale=1.5,
    geo=None,
    inset=0.22,
    style="plane",
    curve=None,
    ball=1.12,
):
    n = round(192 * scale)
    res = n / 192
    start = int(round((info["lo"] - 192 * 0.18) * res))
    if geo:
        start = min(
            start, int((95.5 - max(c[1] + np.sqrt(Q[1, 1]) for c, Q in geo) - 6) * res)
        )
    stop = min(n, int(round((info["hi"] + 192 * 0.12) * res)))
    shape = grid(obj, n, start, stop)
    y, x, z = [
        ((a + 0.5) / res - 0.5).astype("f") for a in np.ogrid[start:stop, :n, :n]
    ]
    dx = info["sign"] * (x - info["axis"])
    dz = info["zsign"] * (z - info["cut"])
    indices = np.rint((info["axis"] + 0.5) * 2 * res - 1 - np.arange(n)).astype(int)
    reflect = shape[:, indices.clip(0, n - 1), :]
    weight = (
        ramp((dx - 1) / 8)
        * ramp((y - info["lo"] + 31) / 9)
        * ramp((info["hi"] + 6 - y) / 8)
    )
    # Preserve the one-sided extension on the far side of the split.
    threshold = cutoff
    tail = dz < threshold
    core = np.where(tail, shape, reflect)
    if curve is not None:
        from body_sweep import fill

        tube = fill(y, x, z, curve)
        core = reflect | tube
        if mode == "hybrid":
            # Retain distal pixels inside the loose sweep envelope.
            envelope = fill(y, x, z, curve * [1, 1, 1, 1.4])
            core |= shape & envelope & (dz < cutoff)
            weight = (
                ramp((dx - 1) / 8)
                * ramp((y - info["lo"] + 31) / 9)
                * ramp((info["hi"] + 16 - y) / 8)
            )
    if mode == "trim":
        core = core & shape
    if mode == "none":
        core = shape
    a = shape * (1 - weight) + core * weight
    if geo and style == "open":
        # Reconstruct a broad supporting shell from maximal interior balls.
        radius = ball * max(np.sqrt(np.linalg.eigvalsh(Q)[0]) for c, Q in geo)
        reduced = a[::2, ::2, ::2] > 0.5
        d = nd.distance_transform_edt(reduced)
        inside = nd.distance_transform_edt(d < radius * res / 2) < radius * res / 2
        opened = nd.zoom(inside.astype("f"), 2, order=1)[
            tuple(slice(0, d) for d in a.shape)
        ]
    if geo:
        for c, Q in geo:
            # Trim a nested ellipsoidal neighborhood only outside its medial plane.
            X = x - 95.5 - c[0]
            Y = 95.5 - y - c[1]
            Z = z - 95.5 - c[2]
            T = np.linalg.inv(Q)
            D = (
                T[0, 0] * X * X
                + T[1, 1] * Y * Y
                + T[2, 2] * Z * Z
                + 2 * (T[0, 1] * X * Y + T[0, 2] * X * Z + T[1, 2] * Y * Z)
            )
            side = np.sign(c[0] + 95.5 - info["axis"])
            plane = X * side + inset * np.sqrt(Q[0, 0])
            if style == "open":
                erosion = ramp((2.5 - D) * 0.85)
                a = a * (1 - erosion) + opened * erosion
            else:
                a *= 1 - ramp((1.55 - D) * 3) * ramp(plane * 0.7)
    a = nd.gaussian_filter(a.astype("f"), sigma * res)
    a[[0, -1], :, :] = 0
    a[:, [0, -1], :] = 0
    a[:, :, [0, -1]] = 0
    v, f, _, _ = marching_cubes(
        a, 0.5, allow_degenerate=False, gradient_direction="ascent"
    )
    v[:, 0] += start
    v = (v[:, [1, 0, 2]] - (n - 1) / 2) * np.array([1, -1, 1]) / (n / 2)
    aa, b, c = v[f.T]
    if (aa * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    lower = native(Mesh(v, f.astype("i")))
    if lower.status() != md.Error.NoError:
        raise ValueError(lower.status())
    pieces = sorted(lower.decompose(), key=lambda q: -q.volume())
    if any(q.volume() > 0.002 for q in pieces[1:]):
        raise ValueError("Detached volume")
    lower = pieces[0]
    lower = decimate(shell(lower), 46500)
    seam = 1 - 2 * (start / res + 6.061) / 192
    upper = native(obj).trim_by_plane((0, 1, 0), seam)
    joined = upper + native(lower).trim_by_plane((0, -1, 0), -seam - 0.004)
    if geo:
        import trimesh

        for c, Q in geo:
            sphere = trimesh.creation.icosphere(subdivisions=4)
            vertices = (sphere.vertices @ np.linalg.cholesky(Q).T + c) / 96
            joined += native(Mesh(vertices, sphere.faces))
    out = shell(joined)
    print("merged", len(out.faces), flush=True)
    if len(out.faces) > 80000:
        out = decimate(out, 80000)
    return fix(out)[0]


if __name__ == "__main__":
    from body_eval import report
    from body_mirror import detect
    from body_probe import dest, inputs
    from lod_repair import validate

    obj, views = inputs()
    info = detect(views)
    models = {"Prior": obj}
    for name, sigma, cut, mode in [
        ("field-base", 1.0, 0, "none"),
        ("field-0", 1.0, 0, "reflect"),
        ("field-4", 1.3, 4, "reflect"),
        ("field-8", 1.5, 8, "reflect"),
    ]:
        try:
            m = field(obj, info, sigma, cut, mode)
            path = dest / (name + ".glb")
            m.save(path)
            out = Mesh.load(path)
            validate(out, 2)
            models[name] = out
        except Exception as e:
            print(name, str(e)[:300], flush=True)
    report(models, "volume")
