"""Controlled faceted render inputs with a shared scale."""

import sys
from pathlib import Path

from arms72_data import Image, Mesh, box, c, np, tm

root = Path("audit/planes73")
c.root = root
tags = ["Stand", "Radio", "Rail", "Clock", "Pocket", "Cap", "Round", "Tilt"]


def flat(m):
    return Mesh(m.vertices[m.faces.ravel()], np.arange(m.faces.size).reshape(-1, 3))


def render(t, m, light=(-0.58, 0.47, 0.66), tint=(208, 164, 110)):
    d = root / t
    d.mkdir(exist_ok=True)
    if not isinstance(m, Mesh):
        assert m.is_volume
        m = Mesh(m.vertices / 96, m.faces)
    m.save(d / "truth.glb")
    mesh = flat(m)
    for name in c.names:
        z, g = mesh.render(name, 192)
        gain = 0.28 + 0.7 * np.maximum(g @ light, 0)
        rgb = gain[..., None] * tint
        Image.fromarray(
            np.dstack([rgb, 255 * np.isfinite(z)]).clip(0, 255).astype("uint8")
        ).save(d / (name + ".png"))


def build():
    for t in tags[:4]:
        src = "Radio" if t == "Radio" else t + "-base"
        render(t, Mesh.load(root.parent / "arms72" / src / "truth.glb"))
    slab = box([128, 98, 60], [0, 0, 0])
    cutter = box([54, 40, 12], [0, 0, 33])
    render("Pocket", tm.boolean.difference([slab, cutter], engine="manifold"))
    sphere = tm.creation.icosphere(subdivisions=5, radius=58)
    sphere.apply_scale([1, 0.77, 0.17])
    sphere.apply_translation([0, 0, 23])
    render("Cap", tm.boolean.union([slab, sphere], engine="manifold"))
    shell = tm.creation.icosphere(subdivisions=4, radius=17)
    render(
        "Round",
        tm.convex.convex_hull(
            (
                shell.vertices[:, None, :] + box([96, 64, 38], [0, 0, 0]).vertices
            ).reshape(-1, 3)
        ),
    )
    slab.apply_transform(tm.transformations.rotation_matrix(0.31, [0, 1, 0]))
    render("Tilt", slab)
    print("ready", flush=True)
    c.cache(tags)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        c.run(sys.argv[1], sys.argv[2:] or tags)
