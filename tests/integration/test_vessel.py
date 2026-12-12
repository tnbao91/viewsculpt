from types import SimpleNamespace

import numpy as np
import pytest

from viewsculpt import Mesh
from viewsculpt.geometry.revolution import profile
from viewsculpt.geometry.vessel import fit, frustum, lathe


def render(depth):
    mesh = lathe((-48, 48, 16, 28), 4, depth, 128)
    views = []
    for name in ["front", "back", "left", "right", "top"]:
        z, n = mesh.render(name, 128)
        tone = 48 + 167 * np.maximum(n @ [0.31, 0.47, 0.75], 0)
        views.append(
            SimpleNamespace(
                mask=np.isfinite(z),
                name=name,
                rgb=np.repeat(tone[..., None], 3, axis=2).astype("uint8"),
            )
        )
    return views


@pytest.mark.parametrize("depth", [0, 22, 60, 90])
def test_lathed_floor(tmp_path, depth):
    views = render(depth)
    params = frustum(profile(views)[1])
    info = {}
    m = fit(views, params, info)
    m.save(tmp_path / "out.glb")
    z = Mesh.load(tmp_path / "out.glb").render("top", 128)[0]
    assert abs(z.max() - z[64, 64] - depth) < 3
    assert info["holdout"] < info["alt_error"]


def test_unobservable():
    views = render(76)
    views[-1].rgb[:] = 144
    with pytest.raises(ValueError, match="cannot distinguish"):
        fit(views, frustum(profile(views)[1]), {})


def test_shoulders_excluded():
    r = np.zeros(128)
    r[10:90] = 30
    r[90:118] = 21
    assert frustum(r) is None
