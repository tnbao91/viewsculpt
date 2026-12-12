from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    pytest.importorskip("igl.predicates")
    pytest.importorskip("pymeshlab")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))


def test_split(bench):
    from body_mirror import detect

    front = np.zeros((192, 192), bool)
    front[22:170, 48:132] = True
    side = front.copy()
    views = [
        SimpleNamespace(name="front", mask=front),
        SimpleNamespace(name="left", mask=side),
    ]
    assert detect(views) is None
    front[130:151, 140:158] = True
    assert detect(views) is None
    side[130:151, 22:38] = True
    info = detect(views)
    assert info["axis"] == 89.5 and info["sign"] == 1 and info["split"] == 21
    views[0].mask = front[:, ::-1]
    assert detect(views)["sign"] == -1


def test_missing_lobe(bench):
    from body_guard import accept

    baseline = {
        k: dict(iou=0.98, recall=0.99)
        for k in ["front", "left", "right", "back", "top"]
    }
    assert accept(baseline, baseline)
    assert not accept(baseline, {**baseline, "left": dict(iou=0.98, recall=0.06)})
    assert not accept(baseline, {**baseline, "top": dict(iou=0.94)})


def test_voxels(bench):
    import trimesh
    from body_probe import grid

    from viewsculpt import Mesh

    box = trimesh.creation.box()
    g = grid(Mesh(box.vertices, box.faces), 32, 0, 32)
    assert g.sum() == 16**3 and g[8:24, 8:24, 8:24].all()


def test_sweep(bench):
    from body_sweep import fill, path

    controls = np.array([3, 4, 7, 9, 6, 8, 15, 4, 12, 2, 3])
    curve = path(controls, np.linspace(0, 1, 30))
    a = fill(*np.ogrid[:20, :20, :20], curve)
    assert a[4, 3, 7] and a[4, 15, 12] and not a[0, 0, 0]
