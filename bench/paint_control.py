"""A negative control: identical sphere with and without painted stripes."""

import json

import numpy as np
import trimesh
from fixtures import photo
from micro_surface import divide, mark, solve
from signal_audit import dest

from audit import plot
from viewsculpt import Mesh, prepare
from viewsculpt.metrics import score


def run():
    n = 192
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=0.78)
    truth = Mesh(sphere.vertices.copy(), sphere.faces.copy())
    report = {}
    images = {}
    for name, striped in [("uniform", False), ("printed", True)]:
        source = {}
        for view in ["front", "left", "right", "back", "top"]:
            z, p = truth.render(view, n)
            image = np.asarray(photo(z, p)).copy()
            if striped:
                bands = (np.abs(p[:, :, 1] - 0.2) < 0.026) | (
                    np.abs(p[:, :, 1] + 0.18) < 0.026
                )
                image[bands, :3] = (image[bands, :3] * 0.46).astype(np.uint8)
            source[view] = image
        views = prepare(source, n, aligned=True)
        flags = mark(truth, views)
        obj = solve(
            divide(truth, flags), views, steps=4, bending=1750, directional=True
        )
        images[name] = obj
        path = dest / f"sphere-{name}.glb"
        obj.save(path)
        obj = Mesh.load(path)
        a = truth.render(37, n)
        b = obj.render(37, n)
        mask = (
            (abs(a[1][:, :, 1] - 0.2) < 0.055)
            & (a[1][:, :, 2] > 0.5)
            & np.isfinite(b[0])
        )
        normal = np.arccos(np.clip((a[1][mask] * b[1][mask]).sum(1), -1, 1))
        report[name] = dict(
            **score(a, b),
            triangles=len(obj.faces),
            band_normal_deg=float(np.rad2deg(normal).mean()),
            band_Z_p95=float(np.percentile(np.abs(a[0][mask] - b[0][mask]), 95)),
        )
    print(json.dumps(report, indent=2))
    (dest / "paint.json").write_text(json.dumps(report, indent=2))
    plot("micro/paint.png", {"Target": truth, **images}, ["front", 37])


if __name__ == "__main__":
    run()
