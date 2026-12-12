from material71_cases import edge49_batch, images, root, score, viewsculpt

from viewsculpt.contour import project

score.root = root
edge49_batch.install()
for t in ["BoomBox-base", "Avocado-base", "Lantern-base"]:
    for detail in [0, 1]:
        mode = "joint" + str(detail)
        vs = viewsculpt.prepare(images(t), 192, aligned=True)
        for v in vs:
            viewsculpt.predict(v, None)
        v, f, _, _ = viewsculpt._build(vs, 192, 4, detail, 1, 1, "joint", True)
        m = project(viewsculpt.Mesh(v / 96, f), vs, steps=5, passes=6)
        m.save(root / t / (mode + ".glb"))
        score.audit(t, mode)
