from pathlib import Path

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh


@pytest.fixture
def repair(monkeypatch):
    pytest.importorskip("igl.predicates")
    pytest.importorskip("pymeshlab")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import lod_repair

    return lod_repair


def test_round_trip(repair, tmp_path):
    s = trimesh.creation.icosphere(subdivisions=2, radius=0.7)
    src, out = tmp_path / "src.glb", tmp_path / "out.glb"
    Mesh(s.vertices, s.faces).save(src)
    info = repair.export(src, out, 160)
    assert info["faces"] == 160 and info["euler"] == 2
    assert not repair.issues(Mesh.load(out))[0].size
    with pytest.raises(FileExistsError):
        repair.export(src, out)
    with pytest.raises(ValueError):
        repair.validate(Mesh(s.vertices, s.faces[1:]))


def test_crossing(repair):
    mesh = Mesh(
        np.array(
            [
                [-1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0.5, -1],
                [0, 0.5, 1],
                [0.5, 0.5, 0],
            ],
            float,
        ),
        np.array([[0, 1, 2], [3, 4, 5]], "i"),
    )
    assert repair.issues(mesh)[1]["pairs"] == 1
    with pytest.raises(ValueError):
        repair.fix(mesh, steps=0)


def test_registration(repair):
    from lod_shift import evaluate

    data = np.random.default_rng(2).normal(size=(3, 64, 64))
    result = evaluate(
        data, np.roll(data, (2, -4), axis=(1, 2)), np.pad(np.ones((20, 20), bool), 22)
    )
    assert (result["dx"], result["dy"]) == (-4, 2)
    assert result["shifted"] == pytest.approx(1)
