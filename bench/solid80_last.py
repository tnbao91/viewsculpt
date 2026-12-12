import sys

from solid80_cases import build, cases, inputs, reconstruct, root

last = {
    "Violet": (135, 61, 19, 5, -8, 24, 1),
    "Olive": (137, 60, 16, 6, 5, -28, 2),
    "Copper": (119, 70, 39, 8, 0, 29, 0),
    "Slate": (128, 50, 20, 7, 7, -14, 1),
}
cases.update(last)
if __name__ == "__main__":
    mode = sys.argv[1]
    for t in last:
        print(t, flush=True)
        if mode == "base":
            build(t)
        out = reconstruct(
            inputs(t), size=192, aligned=True, model=None, check_surface=True
        )
        out.save(root / t / (mode + ".glb"))
        print(out.report.get("links"), flush=True)
