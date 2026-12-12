"""Side silhouettes can disagree locally when a bowl has external details."""

import numpy as np
import pytest

from viewsculpt.geometry.basin import consensus


def arcs(delta, width=8, count=4):
    y = np.arange(19, -16, -1, dtype=float)
    edges = np.tile(np.sqrt(61**2 - (y - 27) ** 2)[:, None], (1, 8))
    edges[8 : 8 + width, :count] += delta
    return [(22, y.repeat(2), pair.ravel()) for pair in np.hsplit(edges, 4)]


@pytest.mark.parametrize("count", [2, 4])
def test_local_protrusions(count):
    np.testing.assert_allclose(consensus(arcs(5, count=count), 61), (27, 22, 61))


@pytest.mark.parametrize(
    "delta,width,count", [(-5, 8, 2), (5, 22, 2), (5, 8, 6), (0, 8, 2), (18, 8, 2)]
)
def test_refuse_contradictions(delta, width, count):
    with pytest.raises(ValueError):
        consensus(arcs(delta, width, count), 61)


def test_missing_rows():
    items = arcs(5)
    items[1][1][4:6] += 1
    with pytest.raises(ValueError):
        consensus(items, 61)
