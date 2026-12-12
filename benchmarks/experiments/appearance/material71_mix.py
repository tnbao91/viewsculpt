from material71_cases import Mesh, images, root, score, tags, viewsculpt

from viewsculpt.polish import filtered

score.root = root
for t in tags[::2]:
    p = root / t
    vs = viewsculpt.prepare(images(t), 192, aligned=True)
    for method in (
        ["standard", "joint0"]
        if t.startswith("Avocado")
        else ["no-photo", "joint0"]
        if t.startswith("BoomBox")
        else ["no-photo"]
    ):
        if not (p / (method + ".glb")).exists():
            continue
        m = Mesh.load(p / (method + ".glb"))
        mesh = filtered(m, vs, 0.14, 14)
        mode = "mix-" + method
        mesh.save(p / (mode + ".glb"))
        score.audit(t, mode)
