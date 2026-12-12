"""Screen a range of albedo changes without altering the known sphere geometry."""

import csv

import numpy as np
import trimesh
from fixtures import photo
from model_audit import names
from paint_guard import inspect
from polish_clay import refine_candidate
from signal_audit import dest

from viewsculpt import Mesh, prepare


def run():
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=0.78)
    truth = Mesh(sphere.vertices.copy(), sphere.faces.copy())
    refs = {a: truth.render(a, 192) for a in names}
    with (dest / "screen.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(
            ["pattern", "gain", "flagged", "max_outlier_fraction", "max_color_fraction"]
        )
        for mode in ["bands", "dots", "paint", "thin"]:
            for gain in [1.0, 0.9, 0.75, 0.6, 0.46]:
                source = {}
                for view, (z, p) in refs.items():
                    image = np.asarray(photo(z, p)).copy()
                    y = p[:, :, 1]
                    m = (np.abs(y - 0.2) < 0.026) | (np.abs(y + 0.18) < 0.026)
                    if mode == "dots":
                        m = np.cos(p[:, :, 0] * 24) * np.cos(y * 24) > 0.7
                    if mode == "thin":
                        m = abs(y - 0.23) < 0.008
                    channels = 1 if mode == "paint" else 3
                    image[m, :channels] = (image[m, :channels] * gain).astype(np.uint8)
                    source[view] = image
                views = prepare(source, 192, aligned=True)
                checks = inspect(truth, views)
                flagged = any(v["reason"] for v in checks.values())
                if gain == 0.46 and mode == "bands":
                    obj, report = refine_candidate(truth, views)
                    assert not report["applied"] and np.array_equal(
                        obj.vertices, truth.vertices
                    )
                w.writerow(
                    [
                        mode,
                        gain,
                        flagged,
                        max(r["outliers"] for r in checks.values()),
                        max(r["color"] for r in checks.values()),
                    ]
                )
                print(mode, gain, flagged, flush=True)


if __name__ == "__main__":
    run()
