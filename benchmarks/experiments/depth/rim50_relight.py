"""Re-light the exported geometry at double resolution in oblique views."""

import sys

import numpy as np
from rim50_panel import meshes
from rim50_review import dst, review, tags


def evaluate(t, meshes=meshes, dst=dst):
    shapes = meshes(t)
    lights = np.array([[0.7, 0.45, 0.46], [-0.41, 0.24, 0.89], [0.1, -0.84, 0.52]])
    lights /= np.linalg.norm(lights, axis=1)[:, None]
    rows = []
    for angle in [-56, -33, 29, 61]:
        images = []
        for m in shapes:
            z, n = m.render(angle, 384)
            images.append(
                np.where(
                    np.isfinite(z)[:, :, None],
                    0.2 + 0.8 * np.maximum(n @ lights.T, 0),
                    0,
                )
            )
        for i, (a, b) in enumerate(
            zip(*[abs(x - images[0]).mean((0, 1)) * 255 for x in images[1:]])
        ):
            rows.append(dict(tag=t, angle=angle, light=i, before=a, after=b))
    review.save(dst / f"{t}-relit.csv", rows)
    print(
        t,
        np.mean([r["before"] for r in rows]),
        np.mean([r["after"] for r in rows]),
        flush=True,
    )


if __name__ == "__main__":
    for t in sys.argv[1:] or tags:
        evaluate(t)
