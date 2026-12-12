"""Guard the default selector and legacy route."""

import numpy as np
import pytest
from research_geometry import reconstruct
from test_support import sphere

from viewsculpt.fusion.multiview import topology
from viewsculpt.mesh.surface import conflicts


def test_five_view_selection():
    pytest.importorskip("igl.predicates")
    seq = sphere()
    out = reconstruct(seq, size=64, aligned=True, model=None, steps=1, color=True)
    report = out.report["multiview"]
    assert set(report["candidates"]) == {"standard", "joint"}
    assert report["selected"] in report["candidates"]
    assert report["parts"] == 1 and report["handles"] == 0
    assert np.all(np.array(report["mask_errors"]) <= report["initial_mask_errors"])
    assert not conflicts(out.mesh.vertices, out.mesh.faces)[0].size
    assert out.mesh.colors.shape == out.mesh.vertices.shape


@pytest.mark.parametrize(
    "mode",
    [
        "classic",
        "uncalibrated",
        "partial",
        "thickness",
        "carve",
        "no_steps",
        "no_predictions",
    ],
)
def test_original_path(mode):
    opts = dict(size=64, model=None, aligned=True, steps=1)
    seq = sphere()
    if mode == "classic":
        opts["fusion"] = "classic"
    if mode == "uncalibrated":
        opts["aligned"] = False
    if mode == "partial":
        seq = seq[:-1]
    if mode == "thickness":
        opts["thickness"] = 0.9
    if mode == "carve":
        opts["carve"] = 0.8
    if mode == "no_steps":
        opts["steps"] = 0
    if mode == "no_predictions":
        for view in seq:
            view.normal = view.depth = None
    out = reconstruct(seq, **opts)
    assert "multiview" not in out.report
    assert topology(out.mesh.vertices, out.mesh.faces)[0] >= 1
