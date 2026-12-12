import numpy as np
import trimesh

from viewsculpt.geometry.contour import errors
from viewsculpt.inputs.images import View
from viewsculpt.mesh import Mesh
from viewsculpt.refinement.polish import filtered, settings

names = ["front", "left", "back", "right", "top"]


def test_pigment_vs_shading():
    mask = np.ones((48, 48), bool)
    i, j = np.indices(mask.shape)
    stripes = (j % 4 < 2)[..., None]

    def decide(a, b):
        rgb = np.where(stripes, a, b).astype("uint8")
        return settings([View(k, rgb, mask) for k in names])

    assert decide([50, 60, 70], [150, 180, 210]) is None
    assert decide([60, 30, 25], [100, 220, 80])["detail"] == 0
    assert decide([10] * 3, [110] * 3)["detail"] == 0


def test_polish_preserves_contours():
    obj = trimesh.creation.icosphere(subdivisions=3, radius=0.71)
    m = Mesh(
        obj.vertices
        * (1 + np.random.default_rng(17).normal(0, 0.013, (len(obj.vertices), 1))),
        obj.faces,
    )
    views = [View(k, None, np.isfinite(m.render(k, 96)[0])) for k in names]
    b = filtered(m, views, 0.14, 14)
    assert not any(x.any() for x in errors(b, views))
    assert np.std(np.linalg.norm(b.vertices, axis=1)) < np.std(
        np.linalg.norm(m.vertices, axis=1)
    )
    assert np.array_equal(b.faces, m.faces)
