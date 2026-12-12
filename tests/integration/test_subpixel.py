import json

import numpy as np
import pytest
from PIL import Image
from research_geometry import reconstruct
from test_registration import box

from viewsculpt import prepare, prepare_registered, register_views
from viewsculpt.inputs.subpixel import recover


def affine(a, dy, dx):
    return np.asarray(
        Image.fromarray(a).transform(
            (len(a), len(a)),
            Image.Transform.AFFINE,
            (1, 0, -dx, 0, 1, -dy),
            resample=Image.Resampling.BILINEAR,
        )
    )


@pytest.mark.parametrize("camera", ["front", "left", "top", "back", "right", "bottom"])
@pytest.mark.parametrize("delta", [(-1.5, 2.5), (-1.13, 2.74), (0, 0.375), (3.7, 0)])
def test_restore(camera, delta):
    data = box(True)
    shifted = affine(data[camera], *delta)
    copy = shifted.copy()
    views, info = prepare_registered({**data, camera: shifted}, 80)
    json.dumps(info, allow_nan=False)
    assert info["applied"] and camera not in info["fixed_views"]
    np.testing.assert_allclose(
        info["total_shifts_yx"][camera], -np.asarray(delta), atol=0.005
    )
    for v in views:
        assert np.array_equal(v.mask, data[v.name][:, :, 3] > 0)
        assert (
            np.abs(v.rgb[v.mask].astype(float) - data[v.name][v.mask, :3]).mean() < 1.6
        )
    assert np.array_equal(copy, shifted)
    assert not register_views(views)[1]["applied"]


def test_preserve_without_proof():
    data = box()
    alpha = data["front"][..., 3]
    alpha[38, 38] = 120
    assert recover(data["front"]) is None
    with_alpha = affine(data["left"], 0, 0.3)
    data["left"] = with_alpha
    masks = {"left": with_alpha[..., 3] >= 128}
    expected = prepare(data, 80, masks=masks, aligned=True)
    result, info = prepare_registered(data, 80, masks)
    assert not info["applied"] and info["subpixel_yx"] == {}
    for a, b in zip(expected, result, strict=True):
        assert np.array_equal(a.rgb, b.rgb)
        assert np.array_equal(a.mask, b.mask)


def test_no_maps():
    with pytest.raises(ValueError, match="original images"):
        reconstruct(
            prepare(box(), 80, aligned=True), size=80, subpixel=True, model=None
        )


def test_total_limit():
    data = box()
    data["front"] = affine(data["front"], 10.3, 0)
    with pytest.raises(ValueError, match="Excessive"):
        prepare_registered(data, 80)


def test_rescaled_units():
    data = box()
    data["left"] = affine(data["left"], 0, 0.25)
    _, info = prepare_registered(data, 160)
    np.testing.assert_allclose(info["total_shifts_yx"]["left"], [0, -0.5], atol=0.01)
