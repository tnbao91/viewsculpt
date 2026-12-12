import sys

from sweep79_cases import c, root, shape, shapes

new = {
    "Cedar": (132, 18, 49, -7, -19),
    "Mist": (117, 26, 46, 9, 25),
    "Sun": (122, 21, 39, 8, -13),
    "Bay": (106, 15, 43, 0, 90),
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
        s.main("fresh-")
    else:
        for t in new:
            if mode == "before":
                shape(t)
            r = c.viewsculpt.reconstruct(
                c.images(t), aligned=True, size=192, model=None, check_surface=True
            )
            r.save(root / t / (mode + ".glb"))
            print(t, r.report.get("links"), flush=True)
