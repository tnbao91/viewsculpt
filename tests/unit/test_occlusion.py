from types import SimpleNamespace

import numpy as np
import pytest
from skimage.measure import marching_cubes

from viewsculpt.fusion.occlusion import carve, discontinuity, impact
from viewsculpt.geometry.volume import integrate


def test_preserve_depth_step():
    mask = np.ones((36, 36), bool)
    depth = np.zeros(mask.shape)
    depth[:, 18:] = 24
    normal = np.zeros((*mask.shape, 3))
    normal[:, :, 2] = 1
    v = SimpleNamespace(mask=mask, depth=depth)
    assert discontinuity(v)
    smooth = integrate(mask, depth, normal, 0.05)
    assert np.max(abs(smooth - depth)) > 8
    assert np.allclose(
        integrate(mask, depth, normal, 0.05, preserve_jumps=True), depth, atol=1e-3
    )
    mask[:, 17] = False
    assert not discontinuity(v)


def test_loss_measured_on_three_axes():
    block = np.ones((5, 7, 9), bool)
    cut = block.copy()
    cut[:, :, 5:] = False
    assert impact(block, cut) == (140, 48)
    cut = block.copy()
    cut[2, 3, 3] = False
    assert impact(block, cut) == (1, 0)


def test_reject_loss_of_silhouette():
    x, y, z = np.indices((41, 41, 41), dtype="f") - 20
    field = np.clip(15.3 - np.sqrt(x * x + y * y + z * z), -3, 3)
    pts, faces, *_ = marching_cubes(field, 0)
    depth = x[:, :, 0].copy()
    depth[:20] += 25
    v = SimpleNamespace(
        name="front", R=np.eye(3), mask=np.ones_like(depth, bool), depth=depth
    )
    caps = {2: {1: (np.full((41, 41, 1), 16), z[:1, :1, :])}}
    with pytest.raises(ValueError, match="No supported"):
        carve(
            field,
            [v],
            field > 0,
            caps,
            pts,
            faces,
            lambda *args, **kw: (np.full((41, 41, 1), -10), None),
        )


def test_carve_recess_with_all_silhouettes_unchanged():
    x, y, z = np.indices((41, 41, 41), dtype="f") - 20
    field = np.clip(15.3 - np.maximum.reduce([abs(x), abs(y), abs(z)]), -3, 3)
    pts, faces, *_ = marching_cubes(field, 0, allow_degenerate=False)
    front = np.full((41, 41, 1), 15.3, dtype="f")
    recessed = front.copy()
    recessed[14:27, 14:27] = -1
    v = SimpleNamespace(
        name="front",
        R=np.eye(3),
        mask=np.ones((41, 41), bool),
        depth=recessed.squeeze(),
    )
    caps = {2: {1: (front, z[:1, :1, :])}}
    vertices, _, info = carve(
        field, [v], field > 0, caps, pts, faces, lambda *args, **kw: (recessed, None)
    )
    assert info["views"]["front"]["accepted"] and info["lost"] == 0
    assert info["removed"] > 1000
    center = vertices[np.linalg.norm(vertices[:, :2] - 20, axis=1) < 2]
    assert center[:, 2].max() < 24
