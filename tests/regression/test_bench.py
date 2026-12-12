"""Regression checks on actual output GLBs, opt in via VIEWSCULPT_BENCH=1."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh
from viewsculpt.evaluation.metrics import score

root = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1",
    reason="Use make regression-isolated with the verified dataset",
)


@pytest.mark.parametrize("name", ["seal", "loop", "otter", "panel", "bowl"])
def test_glb_geometry(name):
    folder = root / "output/benchmarks" / name
    truth = Mesh.load(folder / "truth.glb")
    scores = {}
    for key in ("base", "cpu", "one", "three"):
        model = Mesh.load(folder / (key + ".glb"))
        tm = trimesh.Trimesh(model.vertices, model.faces, process=False)
        assert tm.is_watertight and tm.is_winding_consistent and tm.volume > 0
        trace = json.loads((folder / (key + ".json")).read_text())
        assert trace["views"] == (
            ["front", "left", "back"] if key == "three" else ["front"]
        )
        if key in ["one", "three"]:
            assert trace["normal_views"] == trace["views"]
        scores[key] = {}
        for angle in ["front", 37]:
            stats = score(truth.render(angle, 192), model.render(angle, 192))
            report = json.loads((folder / (key + "-metrics.json")).read_text())[
                str(angle)
            ]
            assert stats["depth_mae"] == pytest.approx(report["depth_mae"], abs=1.0e-5)
            scores[key][angle] = stats
    for variant in ["one", "three"]:
        assert scores[variant]["front"]["iou"] > 0.95
        assert scores[variant]["front"]["detail_corr"] > 0.25
        assert (
            scores[variant]["front"]["normal_deg"]
            < scores["base"]["front"]["normal_deg"]
        )
        assert (
            scores[variant][37]["relative_depth_mae"]
            < scores["base"][37]["relative_depth_mae"]
        )


@pytest.mark.parametrize("name", ["seal", "panel"])
def test_fine_features(name):
    def depths(key):
        z = Mesh.load(root / "output/benchmarks" / name / (key + ".glb")).render(
            size=192
        )[0]
        a = (np.arange(192) - 95.5) / 96
        x, y = np.meshgrid(a, -a)
        r = np.hypot(x, y)

        def med(mask):
            return np.median(z[mask])

        if name == "seal":
            top = med((r > 0.51) & (r < 0.52))
            return np.array([top - med(r < 0.24), top - med((r > 0.555) & (r < 0.565))])
        top = med((abs(x) < 0.04) & (abs(y) < 0.35))
        return np.array(
            [
                top - med((x + 0.31) ** 2 + (y - 0.09) ** 2 < 0.08**2),
                top
                - med((abs(x - 0.25 - 0.1 * np.sin(7 * y)) < 0.006) & (abs(y) < 0.32)),
                med((x - 0.56) ** 2 + y * y < 0.025**2) - top,
            ]
        )

    truth = depths("truth")
    for variant in ["one", "three"]:
        measured = depths(variant)
        assert np.all(measured > 0)
        assert abs(measured[0] - truth[0]) < 2
        assert abs(measured[1] - truth[1]) < 1
        if name == "panel":
            assert abs(measured[2] - truth[2]) < 1.5


def test_recess_sign_under_low_light():
    """Regress the previously inverted surface under illumination from below."""
    folder = root / "output/benchmarks" / "frozen"
    a = (np.arange(192) - 95.5) / 96
    x, y = np.meshgrid(a, -a)

    def measures(key):
        z = Mesh.load(folder / (key + ".glb")).render(size=192)[0]

        def med(u, v):
            return np.median(z[(x - u) ** 2 + (y - v) ** 2 < 0.04**2])

        t = med(0.1, 0.44)
        return np.array(
            [t - med(-0.25, 0.1), t - med(0.32, -0.19), med(0.32, 0.12) - t]
        )

    truth = measures("truth")
    for k in ["one", "three"]:
        val = measures(k)
        assert (val > 0).all()
        assert np.max(abs(val - truth)) < 3
