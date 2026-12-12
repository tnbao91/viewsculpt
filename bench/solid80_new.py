import sys

import solid80_cases as c

new = {
    "Stone": (127, 54, 32, 10, 0, -28, 0),
    "Drop": (130, 74, 33, 15, 0, 21, 0),
    "Clock": (105, 89, 26, 9, 7, 16, 1),
    "Banner": (142, 71, 18, 6, 0, -27, 2),
    "Blue": (126, 63, 18, 5, -6, 33, 1),
    "Letter": (119, 69, 19, 8, 0, -24, 1),
}
c.cases.update(new)
if __name__ == "__main__":
    mode = sys.argv[1]
    print(c.reconstruct.__module__)
    for t in new:
        print(t, flush=True)
        if mode == "base":
            c.build(t)
            for k, p in c.inputs(t).items():
                rgba = c.np.array(c.Image.open(p))
                if t == "Letter" and k == "front":
                    rgba[57:76, 83:87, :3] = 20
                    rgba[72:76, 83:101, :3] = 20
                if t == "Blue":
                    rgba = rgba[:, :, [2, 1, 0, 3]]
                c.Image.fromarray(rgba).save(p)
        r = c.reconstruct(
            c.inputs(t), aligned=True, size=192, model=None, check_surface=True
        )
        r.save(c.root / t / (mode + ".glb"))
        print(r.report.get("links"), flush=True)
