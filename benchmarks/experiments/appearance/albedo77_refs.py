from albedo77 import root as out
from albedo77 import tags
from material71_cases import (
    Image,
    fragments,
    map_coordinates,
    names,
    np,
    root,
    rotation,
    trimesh,
)
from oblique_audit import angles
from transfer_review import yaws

from viewsculpt.mesh import render as rasterize


def cameras():
    for k in names:
        yield k, rotation(k)
    for i, (az, el) in enumerate(angles + [(y, 0) for y in yaws]):
        p = np.deg2rad(el)
        R = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        yield "new%d" % i, R @ rotation(az)


def render(k, folder=root, angle=0, label=None, light=(-0.53, 0.54, 0.65)):
    path = folder / (k + ".glb")
    if not path.exists():
        path = folder / k / (k + ".gltf")
    parts = trimesh.load(path, process=False).dump()
    v = (
        np.concatenate([m.vertices for m in parts])
        @ rotation(angle + (90 if k == "BarramundiFish" else 0)).T
    )
    v = (v - (v.min(0) + v.max(0)) / 2) * 1.68 / np.ptp(v, axis=0).max()
    uv = np.concatenate([m.visual.uv for m in parts])
    f = np.vstack(
        [
            m.faces + offset
            for m, offset in zip(
                parts, np.cumsum([0] + [len(m.vertices) for m in parts])
            )
        ]
    )
    labels = np.repeat(np.arange(len(parts)), [len(m.faces) for m in parts])

    p = out / (label + "-base")
    p.mkdir(exist_ok=True)
    for name, R in cameras():
        z, n = rasterize(v * 96, f, R, 192)
        ids, bary, _ = fragments(v @ R.T * 96, f, 192)
        assert np.array_equal(np.isfinite(z), ids >= 0)
        rgb = np.zeros((*ids.shape, 3))
        for i, part in enumerate(parts):
            mask = (ids >= 0) & (labels[ids] == i)
            q = (uv[f[ids[mask]]] * bary[mask, :, None]).sum(1)
            mat = part.visual.material
            factor = mat.baseColorFactor
            gain = 1 if factor is None else (np.asarray(factor[:3]) / 255) ** (1 / 2.2)
            if mat.baseColorTexture is None:
                rgb[mask] = 255 * gain
                continue
            if (q < 0).any() or (q > 1).any():
                q %= 1
            tex = np.asarray(mat.baseColorTexture.convert("RGB"))
            pos = [(1 - q[:, 1]) * (len(tex) - 1), q[:, 0] * (tex.shape[1] - 1)]
            rgb[mask] = gain * np.stack(
                [
                    map_coordinates(c, pos, order=1, mode="nearest")
                    for c in tex.transpose(2, 0, 1)
                ],
                1,
            )
        g = 0.32 + 0.64 * np.clip(n @ light, 0, 1) + 0.04 * n[:, :, 2]

        if name in names:
            image = np.array(Image.open(folder / p.name / (name + ".png")))
            src = (
                np.dstack([rgb * g[..., None], 255 * np.isfinite(z)])
                .clip(0, 255)
                .astype("uint8")
            )
            assert np.array_equal(src[..., 3], image[..., 3])
            err = abs(src.astype(float) - image)[src[..., 3] > 0].mean()
            if err:
                print(label, name, err, flush=True)
        np.savez_compressed(
            p / (name + ".npz"),
            rgb=rgb.clip(0, 255).astype("uint8"),
            z=z.astype("f"),
            N=n.astype("f"),
        )
    print(label, flush=True)


if __name__ == "__main__":
    for t in tags:
        k = t.split("-")[0]
        if k.endswith("Turn"):
            render(k[:-4], angle=31, label=k, light=(0.74, 0.42, 0.52))
        else:
            render(k, label=k)
