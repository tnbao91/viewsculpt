import sys

from solid80_cases import Image, build, cases, inputs, np, reconstruct, root

hold = {
    "Beryl": (129, 57, 14, 4, 8, 19, 1),
    "Coral": (144, 56, 22, 8, -9, -25, 2),
    "Mint": (114, 70, 30, 12, 0, 26, 0),
    "Chalk": (115, 62, 23, 4, 6, -22, 1),
    "Vale": (139, 61, 19, 5, 0, 31, 2),
}
cases.update(hold)
if __name__ == "__main__":
    mode = sys.argv[1]
    for t in hold:
        print(t, flush=True)
        if mode == "base":
            build(t)
            for k, p in inputs(t).items():
                rgba = np.array(Image.open(p))
                if t == "Chalk" and k == "back":
                    rgba[41:71, 78:111, :3] = 30
                rgba = rgba[:, :, [1, 0, 2, 3]]
                Image.fromarray(rgba).save(p)
        out = reconstruct(
            inputs(t), size=192, aligned=True, model=None, check_surface=True
        )
        out.save(root / t / (mode + ".glb"))
        print(out.report.get("links"), flush=True)
