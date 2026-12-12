import numpy as np
import pytest

from viewsculpt.geometry.linear_edges import correct, plain
from viewsculpt.geometry.volume import signed


@pytest.mark.parametrize("turns", range(4))
def test_subpixel_fit(turns):
    y, x = np.indices((128, 128))
    edge = 24 + 0.17 * x
    mask = (y > edge) & (y < 100) & (x >= 10) & (x < 118)
    field = np.rot90(signed(mask), turns)
    correct(field, np.rot90(mask, turns))
    fitted = np.rot90(field, -turns)
    assert np.array_equal(fitted > 0, mask)
    cols = np.arange(20, 105)
    row = np.floor(edge[0, cols]).astype(int) + 1
    assert np.mean(abs(row - fitted[row, cols] - edge[0, cols])) < 0.1


def test_plain_rejects_detail():
    mask = np.zeros((128, 128), bool)
    mask[10:118, 10:118] = True
    rgb = np.full((128, 128, 3), 100, dtype=np.uint8)
    assert plain(mask, rgb)
    rgb[:, ::3] = 10
    assert not plain(mask, rgb)
    mask[30, 30] = False
    assert not plain(mask, np.zeros_like(rgb))
