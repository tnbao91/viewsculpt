"""Independent cast-shadow experiment with an uncalibrated distant light."""

import numpy as np
from depth55 import cases, root
from edge49_review import save
from PIL import Image
from rib54_shadows import shadow
from scipy.ndimage import gaussian_filter

from viewsculpt import Mesh
from viewsculpt.shadow_depth import infer


def run():
    rows = []
    for t in cases:
        for gap in [2, 10]:
            m = Mesh.load(root / t / f"gap{gap}.glb")
            z, n = m.render("front", 192)
            for az, el in [(160, 35), (20, 47), (145, 53)]:
                _, shade = shadow(m, "front", [24, 168, 45, 147], az, el)
                g = np.full_like(z, 230.0)
                g[45:147, 24:168] = shade
                g = gaussian_filter(g, cases[t][5]).astype("uint8")
                Image.fromarray(g).save(root / t / f"light-{gap}-{az}.png")
                try:
                    d, s, w = infer(g, np.isfinite(z))
                except (ValueError, IndexError):
                    d = s = w = np.nan
                rows.append(
                    dict(
                        tag=t,
                        gap=gap,
                        az=az,
                        true=gap + cases[t][0],
                        pred=d,
                        slope=s,
                        width=w,
                    )
                )
                print(t, az, gap + cases[t][0], np.round([d, s, w], 2), flush=True)
    save(root / "light.csv", rows)


if __name__ == "__main__":
    run()
