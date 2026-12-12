from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def curves(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import curve_detect
    import curve_search

    return curve_detect, curve_search


def test_uniform(curves):
    from viewsculpt import prepare

    detect, _ = curves
    im = np.zeros((96, 96, 4), "uint8")
    im[15:81, 15:81] = [150, 150, 150, 255]
    view = prepare(im, 96, aligned=True)[0]
    center, conf, clusters = detect.groups(view)
    assert not clusters and conf == 0 and center == 47.5


def test_symmetry(curves):
    detect, _ = curves
    h = np.zeros((192, 192))
    for y in range(10, 38):
        h[y, 20 + y] = 35
        h[y, 155 - y] = -38
    center, conf = detect.axis(h)
    assert center == pytest.approx(87.5)
    assert conf == pytest.approx(1)


def test_missing_evidence(curves):
    _, fit = curves
    assert not fit.accept(dict(scores=[[24, 0, 0], [19, 0, 0]]))
    assert not fit.accept(dict(scores=[[-14, -2, 0], [32, 0, 15]]))
    assert fit.accept(dict(scores=[[14, 7, 0], [9, 0, 2]]))


def test_tube(curves):
    pytest.importorskip("igl.predicates")
    pytest.importorskip("pymeshlab")
    from curve_build import tube
    from lod_repair import issues

    from viewsculpt import Mesh

    t = np.linspace(0, 1, 37)
    obj = tube(np.c_[14 * t, t**2 * 4, 3 * t], 0.65)
    assert obj.euler_number == 2 and obj.is_volume
    assert not issues(Mesh(obj.vertices, obj.faces))[0].size


def test_reject_unsubstantiated_mirror(curves):
    from curve_adjust import select

    assert not select([dict(scores=[[-15, 0, 2], [28, 0, 10]])], None)
