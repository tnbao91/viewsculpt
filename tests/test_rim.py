import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import rim

    return rim


def test_both_resolutions_and_stable_masks(stage):
    before = np.array([3.0, 8.0, 0.02, 0.05])
    candidate = before * 0.69
    gain = np.array([40.0, 0.0, 0.0, 0.0, 0.0])
    assert stage.quality(before, candidate, gain, 0, True) == pytest.approx(0.69)
    assert stage.quality(before, candidate, gain, 0, False) is None
    for index in range(4):
        r = candidate.copy()
        r[index] = before[index]
        assert stage.quality(before, r, gain, 0, True) is None
    for g in [[-1000, 0, 0, 0, 0], [50, -6, 0, 0, 0], [2, -4, 0, 0, 0]]:
        assert stage.quality(before, candidate, np.array(g), 0, True) is None


def test_band_excludes_interior_and_high_vertices(stage):
    points = np.array(
        [[18.0, 0, 25], [0, 0, 25], [18, 0, 26], [18, 0, 15], [24, 0, 25]]
    )
    p = dict(u=95.5, v=95.5, width=18, height=12, outer=25, slope=0)
    w = stage.weights(
        SimpleNamespace(vertices=points / 96), SimpleNamespace(R=np.eye(3)), p
    )
    np.testing.assert_array_equal(w, [1, 0, 0, 0, 0])


def test_only_selected_cut(stage, tmp_path):
    folder = tmp_path / "nested"
    folder.mkdir()
    record = dict(
        selected="trial-2.glb",
        params=dict(width=20, height=16),
        view="left",
        trials=[dict(file="trial-2.glb", shrink=1)],
    )
    (folder / "decision.json").write_text(json.dumps(record))
    assert stage.proposal(folder / "trial-2.glb") == ("left", dict(width=19, height=15))
    assert stage.proposal(folder / "trial-1.glb") is None
    assert stage.proposal(tmp_path / "edge.glb") is None
    folder = tmp_path / "planes"
    folder.mkdir()
    record = dict(
        selected="recess.glb", pocket=dict(view="right", params=dict(width=20))
    )
    (folder / "decision.json").write_text(json.dumps(record))
    assert stage.proposal(folder / "recess.glb") == ("right", dict(width=20))


def test_straight_rim_and_tilt(stage):
    from rim_signal import waviness

    y, x = np.ogrid[:768, :768]
    p = dict(u=95.5, v=95.5, width=29, height=18, bevel=5, slope=0.2)
    depth = 18 - 0.2 * ((y + 0.5) / 4 - 96) + x * 0.0
    m = SimpleNamespace(render=lambda *_: (depth * 4, None))
    v = SimpleNamespace(name="front")
    assert waviness(m, v, p) < 1e-10
    depth += np.sin(x * 0.27) * 0.3
    assert waviness(m, v, p) > 0.05
