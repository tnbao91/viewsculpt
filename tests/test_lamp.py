from pathlib import Path

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh
from viewsculpt.images import View


@pytest.fixture
def lamp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import lamp

    return lamp


def test_policy_restored(lamp):
    assert not lamp.split()
    with lamp.policy(True):
        with pytest.raises(RuntimeError), lamp.policy(False):
            assert not lamp.split()
            raise RuntimeError
        assert lamp.split()
    assert not lamp.split()


@pytest.mark.parametrize("drift", [False, True])
def test_lamp_prediction(lamp, drift):
    s = trimesh.creation.icosphere(subdivisions=3, radius=0.75)
    m = Mesh(s.vertices, s.faces)
    views = []
    for i, name in enumerate(["front", "left", "right", "back", "top"]):
        z, p = m.render(name, 96)
        sign = -1 if drift and i % 2 else 1
        gray = 82 + np.maximum(0, p @ [sign * 54, 63, 66]) + 15 * p[:, :, 2]
        views.append(View(name, np.repeat(gray[..., None], 3, axis=-1), np.isfinite(z)))
    record = lamp.select(m, views)
    assert record["separate"] == drift
    if drift:
        assert record["per_view"] < record["shared"] * 0.2
    with lamp.policy(drift):
        models = lamp.lights(m, views[::-1])
        for v in views:
            _, p = m.render(v.name, 96)
            gray = np.maximum(*[p @ g[:3] + g[3] for g in lamp.at(models, v.name)])
            assert np.mean(abs(gray - v.rgb[:, :, 0])[v.mask]) < 1.5
    assert not lamp.split()


def test_few_pixels(lamp):
    assert not lamp.select(None, [View("top", None, np.ones((6, 6), bool))])["separate"]


def test_rotated_light_consensus(lamp):
    from lamp_world import consensus, fit_world

    s = trimesh.creation.icosphere(subdivisions=3, radius=0.75)
    m = Mesh(s.vertices, s.faces)
    axis = np.array([0.5, 0.7, -0.5])
    axis /= np.linalg.norm(axis)
    views = []
    data = []
    for name in ["front", "left", "right", "back", "top"]:
        v = View(name, None, None)
        z, p = m.render(name, 96)
        d = v.R @ axis
        dark = np.array([0, 0, 16, 75])
        lit = dark + np.r_[110 * d, 0]
        img = np.maximum(*[p @ g[:3] + g[3] for g in (lit, dark)])
        v.mask = np.isfinite(z)
        v.rgb = np.repeat(img[..., None], 3, axis=-1)
        views.append(v)
        data.append(
            (v.R, img, v.mask, lit if name not in ("front", "left") else dark, dark)
        )
    assert consensus(views[:4], data[:4]) is None
    estimated = consensus(views, data)
    np.testing.assert_allclose(estimated, axis)
    for v, (_, img, mask, *lights) in zip(
        views, fit_world(m, views, data, estimated), strict=True
    ):
        _, p = m.render(v.name, len(mask))
        predicted = np.maximum(*[p @ g[:3] + g[3] for g in lights])
        np.testing.assert_allclose(predicted[mask], img[mask], atol=0.01)
    with lamp.policy(True, estimated):
        assert lamp.world.get() is estimated
    assert lamp.world.get() is None
