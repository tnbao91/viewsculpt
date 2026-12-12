import numpy as np
from PIL import Image
from register_cases import root, tags


def warp(a, dy, dx, mode=Image.Resampling.BILINEAR):
    return np.array(
        Image.fromarray(a).transform(
            (len(a), len(a)),
            Image.Transform.AFFINE,
            (1, 0, -dx, 0, 1, -dy),
            resample=mode,
        )
    )


if __name__ == "__main__":
    from viewsculpt.subpixel import recover

    rng = np.random.default_rng(73)
    for typ in ["quarter", "half", "random", "bicubic"]:
        scores = []
        for t in tags:
            for k, a in dict(np.load(root / f"{t}.npz")).items():
                dy, dx = {"quarter": (-1.25, 2.25), "half": (-1.5, 2.5)}.get(
                    typ, rng.uniform(-7, 7, 2)
                )
                b = warp(
                    a,
                    dy,
                    dx,
                    Image.Resampling.BICUBIC
                    if typ == "bicubic"
                    else Image.Resampling.BILINEAR,
                )
                r = recover(b)
                if r is None:
                    continue
                rgb, m, p = r
                move = np.rint([dy, dx] - np.array(p)).astype(int)
                original = np.roll(a, move, (0, 1))
                scores.append(
                    [
                        np.max(abs(np.array([dy, dx]) - p - move)),
                        (m != (original[:, :, 3] > 0)).sum(),
                        np.abs(rgb[m].astype(float) - original[m, :3]).mean(),
                    ]
                )
        print(
            typ,
            len(scores),
            np.mean(scores, 0) if scores else "",
            np.max(scores, 0) if scores else "",
            flush=True,
        )
