import json

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, View, clay, detail


def sphere():
    m = trimesh.creation.icosphere(radius=0.7, subdivisions=2)
    return Mesh(np.array(m.vertices), np.array(m.faces))


def inputs(m, pattern=True):
    views = []
    for name in ("front", "left", "back", "right", "top"):
        z, g = m.render(name, 64)
        yy, xx = np.indices(z.shape)
        brightness = 120 + 50 * g[:, :, 2] + 20 * g[:, :, 1]
        if pattern:
            brightness += 20 * np.sin(xx * 2 + yy)
        views.append(
            View(name, np.repeat(brightness[:, :, None], 3, axis=2), np.isfinite(z))
        )
    return views


def test_disconnected_sheets_and_adjoint():
    a = sphere()
    v = np.vstack([a.vertices, a.vertices + 0.01])
    f = np.vstack([a.faces, a.faces + len(a.vertices)])
    kernel = detail.diffusion(v, f)
    displacement = np.zeros_like(v)
    displacement[: len(a.vertices)] = 1
    assert np.allclose(detail.diffuse(kernel, displacement, 14), displacement)
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(2, *v.shape))
    assert np.sum(detail.diffuse(kernel, x, 5) * y) == pytest.approx(
        np.sum(x * detail.diffuse(kernel.T, y, 5))
    )


def test_low_contrast_skips_solver():
    obj = sphere()
    views = inputs(obj, False)
    for v in views:
        v.rgb[:] = 110
    result, report = detail.refine_detail(obj, views, 1.0)
    assert result is obj and report["selected"] is None and not report["trials"]


def test_silhouette_veto_and_fallback(monkeypatch):
    pytest.importorskip("igl.predicates")
    obj = sphere()
    views = inputs(obj)
    monkeypatch.setattr(
        detail,
        "proposals",
        lambda *a: iter(
            [("shift", obj.vertices + [0.08, 0, 0], {}), ("same", obj.vertices, {})]
        ),
    )
    monkeypatch.setattr(clay, "measure", lambda obj, views: 1.0)
    result, report = detail.refine_detail(obj, views, 1.005)
    assert result is obj
    assert len(report["trials"]) == 2
    assert min(report["trials"][0]["delta_iou"]) < -0.002
    assert not any(t["accepted"] for t in report["trials"])
    result, report = detail.refine_detail(obj, views, 10.0)
    assert not report["trials"][0]["accepted"]
    json.dumps(report, allow_nan=False)


def test_solver_reports_valid_mesh():
    pytest.importorskip("igl.predicates")
    obj = sphere()
    views = inputs(obj)
    result, report = detail.refine_detail(obj, views, clay.measure(obj, views))
    assert report["trials"][0]["stage"] == "diffusion"
    assert report["trials"][0]["surface"]["checks"][-1]["pairs"] == 0
    assert np.array_equal(result.faces, obj.faces)
    assert np.isfinite(result.vertices).all()
    json.dumps(report, allow_nan=False)
