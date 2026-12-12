import sys

from sweep79_cases import c, root, shape, shapes

new = {
    "Aster": (130, 16, 45, -4, 16),
    "Dune": (124, 22, 40, 4, -21),
    "Elm": (116, 20, 50, -10, 29),
    "Iris": (112, 24, 41, 0, 0),
}
shapes.update(new)
if __name__ == "__main__":
    mode = sys.argv[1]
    print(c.viewsculpt.__file__, flush=True)
    c.root = root
    if mode == "score":
        import sweep79_score as s

        s.order = list(new)
        s.angles.update({k: v[-1] for k, v in new.items()})
        s.main("verify-")
    else:
        for t in new:
            if mode == "before":
                shape(t)
            r = c.viewsculpt.reconstruct(
                c.images(t), aligned=True, size=192, model=None, check_surface=True
            )
            r.save(root / t / (mode + ".glb"))
            print(t, r.report.get("links"), flush=True)
