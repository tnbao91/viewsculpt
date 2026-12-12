import numpy as np
from slit_cases import Mesh, root

from viewsculpt import prepare
from viewsculpt.sweep import illumination


def check(m, vs):
    _, s, (lit, dark) = illumination(m, vs)
    values = []
    for p, v in s:
        d = v - np.maximum(p @ lit[:3] + lit[3], p @ dark[:3] + dark[3])
        values.append([int((d > 20).sum()), int((d < -20).sum())])
    return np.array(values)


if __name__ == "__main__":
    for f in sorted((root / "probe").glob("*.glb")):
        a = check(
            Mesh.load(f),
            prepare(dict(np.load(f.with_suffix(".npz"))), 192, aligned=True),
        )
        print(f.stem, a.sum(0), a[:, 0], a[:, 1])
