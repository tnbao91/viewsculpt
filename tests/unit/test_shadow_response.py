"""Synthetic paired bevels with a known unit light slope."""

import numpy as np
import pytest

from viewsculpt.geometry.shadow_depth import infer, response


@pytest.mark.parametrize("transfer", ["auto", "srgb", 1.0, 1.8, 2.2, "gamma22"])
@pytest.mark.parametrize("flip", [True, False])
def test_recover_transfer(transfer, flip):
    g = np.full((192, 192), 150.0)
    mask = np.zeros_like(g, bool)
    mask[35:155, 25:167] = True
    angles = np.deg2rad([70, 56, 45, 38, 30, 22, 15, 8, 3, 0])
    for sign, start in [(1, 25), (-1, 166)]:
        g[:, start + sign * np.arange(10)] = 50 + 100 * np.maximum(
            0, np.cos(angles) + sign * np.sin(angles)
        )
    g[:, 47:59] = 50
    if flip:
        g = g[:, ::-1]
    x = g / 255
    if transfer in ("auto", "srgb"):
        x = 1.055 * x ** (1 / 2.4) - 0.055
    else:
        x = x ** (1 / (2.2 if transfer == "gamma22" else transfer))
    y, info = response(np.round(x * 255), mask, transfer)
    assert infer(y, mask)[0] == pytest.approx(12, abs=0.35)
    if transfer == "auto":
        assert info["transfer"] == "srgb"
        assert response(g, mask, "auto")[1]["transfer"] == "linear"


@pytest.mark.parametrize("transfer", [True, 0, -1, 3.5, float("nan"), "unknown"])
def test_bad_transfer(transfer):
    with pytest.raises(ValueError):
        response(np.ones((192, 192)), np.ones((192, 192), bool), transfer)
