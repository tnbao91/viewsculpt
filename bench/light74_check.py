from light74_cases import Mesh, c, cases, group, root, slope

from viewsculpt.shadow import apply, observations

for t in group:
    p = root / t
    vs = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
    data = observations(
        vs,
        (cases[t.removesuffix("RGB")], *slope),
        None if t.endswith("RGB") else p / "second.png",
    )
    b, info = apply(Mesh.load(p / "standard.glb"), vs, data)
    print(t, info, flush=True)
    if info["selected"]:
        b.save(p / "box.glb")
