from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import plane_build

    return plane_build


def test_soft_plane_gradient(stage):
    norms = np.array([[0.04, 0.13, 0.87], [0.6, 0.8, 0], [0.0, 0.0, 1.0]])
    normal = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    prior = stage.planar(normal, 1000)
    loss, grad = prior(norms)
    assert loss > 0 and np.all(grad[1:] == 0)
    step = 1e-6
    direction = np.random.default_rng(53).normal(size=norms.shape)
    finite = (
        prior(norms + step * direction)[0] - prior(norms - step * direction)[0]
    ) / (2 * step)
    assert np.isclose(finite, np.sum(grad * direction))


def test_position_and_relief_sign(stage):
    from fixtures import photo
    from model_audit import names
    from plane_fresh import make

    from viewsculpt import prepare

    for tag in ["deep", "shallow", "raised"]:
        obj = make(tag)
        views = prepare(
            {k: photo(*obj.render(k, 192)) for k in names}, 192, aligned=True
        )
        proposals = list(stage.propose(obj, views[0], stage.lights(obj, views)))
        if tag == "raised":
            assert not proposals
        else:
            assert len(proposals) == 1
            p = proposals[0]
            assert np.allclose([p["u"], p["v"]], [78.5, 90.5], atol=1)


def test_reject_color_and_multiple_failures(stage):
    from plane_preflight import recover

    color = dict(reason="nonuniform color")
    contrast = dict(reason="contrast on low-curvature surface")
    for bad in [dict(front=color), dict(front=contrast, top=contrast)]:
        assert recover(None, [], [], bad, None) == (None, [])


def test_depth_prior_bounded(stage):
    assert stage.guess(dict(slope=0.0, offset=0, bevel=4)) == 7.2
    assert stage.guess(dict(slope=0.11, offset=5, bevel=10)) <= 16


def test_plain_print_does_not_create_pocket(stage):
    import trimesh
    from fixtures import photo
    from model_audit import names
    from paint_guard import inspect
    from plane_preflight import recover

    from viewsculpt import Mesh, prepare

    t = trimesh.creation.box([1.4, 1, 0.5])
    m = Mesh(t.vertices, t.faces)
    images = {k: np.asarray(photo(*m.render(k, 192))).copy() for k in names}
    for k, im in images.items():
        im[im[:, :, 3] > 0, :3] = [177, 179, 182]
    images["front"][65:122, 52:126, :3] = [86, 87, 88]
    views, big = [prepare(images, n, aligned=True) for n in (192, 384)]
    assert not list(stage.propose(m, views[0], stage.lights(m, views)))
    trial, _ = recover(m, views, big, inspect(m, big), 2)
    assert trial is None
