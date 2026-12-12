"""Verify variable wall sampling and ambiguity in the exported geometry."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from viewsculpt import Mesh
from viewsculpt.geometry.revolution import consider, profile
from viewsculpt.geometry.vessel import fit, frustum, lathe
from viewsculpt.geometry.vessel_rings import choose


def inputs(outer, inner):
    mesh = lathe((-48, 48, 16, 28), 4, 71, 128, outer=outer, inner=inner)
    vs = []
    for name in ("front", "back", "left", "right", "top"):
        z, n = mesh.render(name, 128)
        tone = 48 + 167 * np.maximum(n @ [0.31, 0.47, 0.75], 0)
        vs.append(
            SimpleNamespace(
                name=name,
                mask=np.isfinite(z),
                depth=z,
                rgb=np.repeat(tone[..., None], 3, axis=2).astype("uint8"),
            )
        )
    return vs


@pytest.mark.parametrize(
    "outer,inner", [((0.5,), (0.5,)), ((0.1, 0.9), (0.1, 0.9)), ((), (0.5,))]
)
def test_interior_depth(outer, inner, tmp_path):
    vs = inputs(outer, inner)
    info = {}
    m = choose(vs, frustum(profile(vs)[1]), info, fit, lathe)
    m.save(tmp_path / "test.glb")
    z = Mesh.load(tmp_path / "test.glb").render("top", 128)[0]
    assert abs(z.max() - z[64, 64] - 71) < 4
    assert info["holdout"] < 0.85 * info["alt_error"]
    json.dumps(info, allow_nan=False)


def test_flat_warning():
    vs = inputs((), ())
    vs[-1].rgb[:] = 90
    report = {}
    result = (None, None, None, {"multiview": report})
    assert consider(vs, 128, result) is result
    assert report["cavity_depth"]["status"] == "unresolved"
    assert "depth_px" not in report["cavity_depth"]


def test_joint_lighting_and_inner_wall():
    from viewsculpt.refinement.vessel_refine import refine

    vs = inputs((0.3, 0.85), (0.18, 0.8))
    params = frustum(profile(vs)[1])
    initial = dict(
        depth=59,
        width=4,
        shift=-1.5,
        outer=[0.31, 0.79],
        fit=3,
        holdout=3,
        alternative=85,
        alt_error=4,
    )
    mesh, info = refine(vs, params, initial, lathe)
    z = mesh.render("top", 128)[0]
    assert abs(z.max() - z[64, 64] - 71) < 3
    assert info["before_refinement"]["depth"] == 59
    assert info["holdout"] < 1
