from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def filters(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import filter_build

    return filter_build


def test_reject_painted_and_one_sided(filters):
    gain = np.ones(5)
    local = np.ones((2, 5))
    assert filters.supported(gain, local)
    assert not filters.supported(-gain, local)
    local[:, 1:] = 0
    assert not filters.supported(gain, local)
    local[0, 1:] = 2
    local[1, 0] = -1
    assert not filters.supported(gain, local)


def test_connector_needs_close_cap_and_meeting_ends(filters):
    from filter_link import links

    row = dict(
        points=np.linspace([70.0, 71.0, 140.0], [90.0, 70.0, 140.0], 5),
        center=90.0,
        radius=0.6,
    )
    part = [90.0, 64.0, 5.0, 4.0, 4.0, 0.0, 0.0, 46.0]
    assert len(list(links([row], [part]))) == 1
    assert not list(links([row], []))
    assert not list(links([dict(row, center=92.0)], [part]))


def test_keep_previous_relief(filters):
    from types import SimpleNamespace

    obj = SimpleNamespace(
        vertices=np.array([[0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [5.0, 0.0, 1.0]]) / 96
    )
    part = [95.5, 95.5, 3.0, 2.0, 2.0, 0.0, 0.0, 1.0]
    assert filters.protect(obj, [part], []).tolist() == [True, True, False]
