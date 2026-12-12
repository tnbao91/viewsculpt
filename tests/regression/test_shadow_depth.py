"""Shadow displacement relative to a bevel with known projected light."""

import numpy as np
import pytest

from viewsculpt.geometry.shadow_depth import infer


def panel(width):
    g = np.full((192, 192), 130.0)
    mask = np.zeros_like(g, bool)
    mask[40:152, 24:168] = True
    g[:, 26] = 150
    g[:, 165] = 50
    g[:, 48 : 48 + width] = 50
    return g, mask


@pytest.mark.parametrize("width", [6, 9, 15])
@pytest.mark.parametrize("flip", [False, True])
def test_depth(width, flip):
    g, mask = panel(width)
    if flip:
        g, mask = g[:, ::-1], mask[:, ::-1]
    assert infer(g, mask) == pytest.approx((width / 0.75, 0.75, width))


@pytest.mark.parametrize(
    "kind", ["no shadow", "tiny", "gap", "unlit", "rim", "gradient", "not finite"]
)
def test_invalid(kind):
    g, mask = panel(9)
    if kind == "no shadow":
        g[:, 48:57] = 130
    if kind == "tiny":
        g[:, 50:57] = 130
    if kind == "gap":
        mask[:, 75] = False
    if kind == "unlit":
        g[:, 24:168] = 50
    if kind == "rim":
        g[:, 36] = 100
    if kind == "gradient":
        g[:, 50:56] = 61
    if kind == "not finite":
        g[:, 51] = np.nan
    with pytest.raises(ValueError):
        infer(g, mask)


def test_incomplete_views():
    from viewsculpt.geometry.shadow_depth import reconstruct_panel

    with pytest.raises(ValueError, match="five"):
        reconstruct_panel({})


def test_shadowed_pair():
    import os
    from pathlib import Path

    from viewsculpt.geometry.shadow_depth import reconstruct_panel

    if os.getenv("VIEWSCULPT_BENCH") != "1":
        pytest.skip("Requires cast shadow fixtures")
    base = Path(__file__).resolve().parents[2] / "audit/depth55/cast"
    for gap in (2, 10):
        images = {
            k: base / f"stile-{gap}" / f"{k}.png"
            for k in ("front", "top", "left", "back", "right")
        }
        m, p = reconstruct_panel(images)
        assert abs(p["depth"] - 8 - gap) < 0.5
        assert len(p["dividers"]) == 1
        assert abs(m.render("front", 192)[0][90, 65] - (13 - gap)) < 0.5
