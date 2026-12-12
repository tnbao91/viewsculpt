from axis62_holdout import Mesh, np, root

from viewsculpt.tracks import runs

d = root / "research/check-flat"


def load(name):
    return Mesh.load((root / "check-flat" if name == "truth" else d) / (name + ".glb"))


if __name__ == "__main__":
    ms = [load(k) for k in ("truth", "mirror", "right", "left")]
    for m in ms:
        z, n = m.render("front", 192)
        print([(i, runs(np.isfinite(z[i])).tolist()) for i in range(48, 59, 2)])
    for k in ["front", "back", "left", "right"]:
        a, b, c, f = [m.render(k, 192)[1] for m in ms]
        t = a - b
        p = c - f
        print(k, "row truth energy, fitted energy, dot, cosine")
        for i, j in [(0, 50), (50, 53), (53, 57), (57, 62), (62, 146), (146, 192)]:
            x = t[i:j]
            y = p[i:j]
            print(
                i,
                j,
                np.round(
                    [
                        np.sum(x * x),
                        np.sum(y * y),
                        np.sum(x * y),
                        np.sum(x * y)
                        / max(0.001, np.linalg.norm(x) * np.linalg.norm(y)),
                    ],
                    3,
                ),
            )
