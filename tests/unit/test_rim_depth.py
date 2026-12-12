import numpy as np
import pytest
from skimage.measure import marching_cubes

from viewsculpt import Mesh, View
from viewsculpt.fusion.multiview import topology
from viewsculpt.geometry.rim_depth import extent, frames, warp
from viewsculpt.mesh import rotation

pytest.importorskip("igl")


def example(angle):
    x, y, z = np.ogrid[-48:48, -48:48, -48:48]
    sheet = (abs(y - 25) <= 10) & (abs(x) < 33) & (abs(z + 17) < 8)
    posts = (abs(abs(x) - 22) < 3) & (abs(y - 7) < 14) & (abs(z + 17) < 3)
    base = (abs(x) < 37) & (abs(y + 8) < 6) & (abs(z) < 23)
    v, f, *_ = marching_cubes((sheet | posts | base).astype(float), 0.5)
    v = v.astype(float) - 47.5
    R = rotation(angle)
    ref = Mesh(v @ R.T / 48, f[:, ::-1].copy())
    views = []
    for key in ["front", "left", "back", "right", "top"]:
        depth = ref.render(key, 96)[0]
        rgb = np.where(depth[..., None] > 12, 200, 60) * np.ones(3, dtype="uint8")
        views.append(View(key, rgb.astype("uint8"), np.isfinite(depth)))
    return ref, views


@pytest.mark.parametrize(
    "angle,axis", [(0, "front"), (90, "left"), (-90, "right"), (180, "back")]
)
def test_orientation(angle, axis):
    m, vs = example(angle)
    name, b, start, cut, width = next(item for item in frames(vs) if item[0] == axis)
    rim, _, _ = extent(b, start, cut, width)
    assert abs(rim - 15) <= 1


def test_deficit():
    m, vs = example(0)
    _, b, start, cut, width = next(frames(vs))
    rim, low, _ = extent(b, start, cut, width)
    with pytest.raises(ValueError, match="deficit"):
        warp(m, b, start, cut, rim, low)
    v = m.vertices * 48
    v[:, 2] -= (
        np.clip((v[:, 1] - 13) / 3, 0, 1) * np.clip((v[:, 2] + 24) / 15, 0, 1) * 6
    )
    damaged = Mesh(v / 48, m.faces)
    repaired, gap = warp(damaged, b, start, cut, rim, low)
    assert gap > 4
    assert topology(repaired.vertices, repaired.faces) == (1, 1)
    assert (
        abs(repaired.render("front", 96)[0][23, 48] - m.render("front", 96)[0][23, 48])
        < 1
    )


@pytest.mark.parametrize("slope", [-0.25, 0.25])
def test_inclined_rim_uses_both_projections(slope):
    from viewsculpt.geometry.rim_depth import inclined

    _, views = example(0)
    for i, centers in enumerate(((26, 70), (24, 35))):
        row = views[i].mask[44]
        row[:] = False
        for x in centers:
            row[x - 2 : x + 2] = True
    top = views[-1].rgb
    top[:] = 96
    assert inclined(views, 42, 64) is None
    y, x = np.indices((96, 96))
    top[y > 39 + slope * (x - 48)] = 200
    result = inclined(views, 42, 64)
    assert result is not None
    assert np.allclose(result, 39 + slope * (np.arange(96) - 48), atol=1)


def test_four_feet():
    from viewsculpt.geometry.footprint_pair import layout

    _, views = example(0)
    for j, centers in enumerate(((26, 70), (24, 35))):
        mask = views[j].mask
        mask[44] = False
        for x in centers:
            mask[44, x - 2 : x + 2] = True
        mask[61:] = False
        for x in [18, 30, 66, 78]:
            mask[61:91, x - 2 : x + 2] = True
        views[j + 2].mask[:] = mask[:, ::-1]
    y, x = np.indices((96, 96))
    views[-1].rgb[:] = 80
    views[-1].rgb[y > 39 + 0.25 * (x - 48)] = 200
    base, _, legs, info = layout(views, 42, 64)
    assert base == 61 and len(legs) == 4
    assert info["permutation"] == [2, 0, 3, 1]
    views[0].mask[78, 15] = True
    with pytest.raises(ValueError, match="Conflicting feet"):
        layout(views, 42, 64)
    views[2].mask[:] = views[0].mask[:, ::-1]
    with pytest.raises(ValueError, match="Nonuniform"):
        layout(views, 42, 64)
