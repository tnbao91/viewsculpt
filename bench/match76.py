"""Five orthographic inputs with color, height and ambiguity controls."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from planes73_cases import Mesh, box, c, flat, tm

root = Path("audit/match76")
c.root = root
cross = [(-44, -17, 16, 26, 80), (44, 17, 16, 26, 80)]
flip = [(-44, 17, 16, 26, 80), (44, -17, 16, 26, 80)]
row = [(-44, 5, 16, 34, 80), (0, 5, 16, 10, 80), (44, 5, 16, 34, 80)]
palette = [[202, 78, 59], [76, 144, 225], [241, 172, 47], [147, 91, 213]]
base = [122, 186, 172]
cases = {
    "Shift": (cross, [base] * 2),
    "Swap": (flip, [base] * 2),
    "Four": (cross + flip, [base] * 4),
    "Height": ([cross[0], (*cross[1][:4], 54)], [base] * 2),
    "Red": (cross, [palette[0]] * 2),
    "Blue": (flip, [palette[1]] * 2),
    "Full": (cross + flip, [palette[1]] * 4),
    "Mixed": (row, palette[:3]),
    "Short": (row, [base] * 3),
    "Teeth": ([row[0], (0, 5, 16, 34, 80), row[2]], [base] * 3),
    "Decoy": (cross, [base] * 2),
    "Stain": (cross, palette[:2]),
    "Noise": (flip, palette[:2]),
}


def make(t, items, colors):
    p = root / t
    p.mkdir(exist_ok=True)
    solids = [box([124, 24, 68], [0, -40, 0])] + [
        box([w, h, d], [x, h / 2 - 28, z]) for x, z, w, d, h in items
    ]
    body = tm.boolean.union(solids, engine="manifold")
    m = Mesh(body.vertices / 96, body.faces)
    m.save(p / "truth.glb")
    rng = np.random.default_rng(876)
    for k in c.names:
        z, n = flat(m).render(k, 192)
        label = np.zeros(z.shape, int)
        for i, part in enumerate(solids[1:]):
            depth = Mesh(part.vertices / 96, part.faces).render(k, 192)[0]
            label[np.isfinite(depth) & np.isclose(depth, z, atol=0.01)] = i + 1
        rgb = (
            np.array([base] + colors)[label]
            * (0.28 + 0.7 * np.maximum(n @ [0.46, 0.55, 0.69], 0))[..., None]
        )
        if t == "Decoy" and k == "top":
            for x, b, w, d, h in flip:
                rgb[
                    96 + b - d // 2 : 96 + b + d // 2, 96 + x - w // 2 : 96 + x + w // 2
                ] = palette[1]
        if t == "Stain" and k == "right":
            rgb[80:106, 72:90] = [220, 32, 66]
        if t == "Noise":
            rgb += rng.normal(0, 1.4, rgb.shape)
        Image.fromarray(
            np.dstack([rgb.clip(0, 255), 255 * np.isfinite(z)]).astype("uint8")
        ).save(p / (k + ".png"))


def run(mode, tags):
    c.score.root = root
    for t in tags:
        p = root / t
        r = c.viewsculpt.reconstruct(c.images(t), aligned=True, size=192, model=None)
        r.save(p / (mode + ".glb"))
        print(t, r.report.get("sections"), flush=True)
        c.score.audit(t, mode)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        for t, args in cases.items():
            make(t, *args)
        for a, b in [("Shift", "Swap"), ("Shift", "Four"), ("Short", "Teeth")]:
            assert all(
                (root / a / (k + ".png")).read_bytes()
                == (root / b / (k + ".png")).read_bytes()
                for k in c.names
            )
    else:
        run(mode, cases)
