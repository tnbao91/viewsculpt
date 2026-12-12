from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import nested

    return nested


def test_basin_topology(stage):
    z = np.full((192, 192), 25.0)
    z[55:100, 44:130] = 19
    assert not list(stage.regions(z))
    z[65:85, 54:68] = 24
    assert not list(stage.regions(z))
    z[65:85, 91:108] = 24
    rows = list(stage.regions(z))
    assert len(rows) == 1 and len(rows[0][2]) == 2
    z[67:78, 73:85] = -np.inf
    assert not list(stage.regions(z))
    assert not list(stage.regions(np.full_like(z, -np.inf)))


def test_skip_flat_or_ambiguous_light(stage):
    from types import SimpleNamespace

    z = np.full((192, 192), 25.0)
    z[55:100, 44:130] = 19
    z[65:85, 54:68] = 24
    z[65:85, 91:108] = 24
    m = SimpleNamespace(render=lambda *_: (z, None))
    view = SimpleNamespace(name="front", rgb=np.full((192, 192, 3), 180.0), mask=z > 0)
    assert not list(stage.describe(m, view, {"front": [[45.0, 60.0, 80.0, 100.0]]}))
    assert not list(stage.describe(m, view, {"front": [[0.0, 60.0, 80.0, 100.0]]}))


def test_depth_preference(stage):
    rows = [
        dict(file="deep", accepted=True, gain=[100], depth=10),
        dict(file="small", accepted=True, gain=[95], depth=6),
        dict(file="invalid", accepted=False, gain=[200], depth=2),
        dict(reason="failed"),
    ]
    assert stage.choose(rows) == "small"
    assert stage.choose(rows[::-1]) == "small"
    rows[1]["gain"] = [70]
    assert stage.choose(rows) == "deep"
    assert stage.choose(rows[2:]) is None
