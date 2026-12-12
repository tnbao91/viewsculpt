from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import research_pipeline as pipeline
from research_build import main

from viewsculpt import Mesh

DATA = Path(__file__).resolve().parents[1] / "fixtures/otter"
IMAGES = {name: DATA / f"{name}.png" for name in pipeline.SIDES}


def test_only_four_views_reach_worker(monkeypatch, tmp_path):
    def generate(folder, model_dir, seed):
        assert {p.stem for p in folder.iterdir()} == set(pipeline.SIDES)
        assert model_dir == tmp_path
        return Mesh(
            np.array([[-1.0, -1, 0], [1, -1, 1], [0, 1, -1]]), np.array([[0, 1, 2]])
        ), {"seconds": 1}

    @contextmanager
    def renderer(n):
        assert n == 192

        def render(mesh, name):
            return np.zeros((n, n)), None

        yield render

    monkeypatch.setattr(pipeline, "generate", generate)
    monkeypatch.setattr(pipeline, "renderer", renderer)
    base = pipeline.reconstruct(IMAGES, model_dir=tmp_path)
    result = pipeline.reconstruct(
        {**IMAGES, "top": DATA / "top.png"}, model_dir=tmp_path
    )
    assert result.report["model"] == "Hunyuan3D-2mv"
    assert result.report["validation_views"] == ["top"]
    assert set(result.report["silhouette_iou"]) == set(IMAGES) | {"top"}
    np.testing.assert_array_equal(base.mesh.vertices, result.mesh.vertices)
    result.save(tmp_path / "mesh.glb")
    assert (tmp_path / "mesh.json").is_file()


def test_missing_weights_never_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("VIEWSCULPT_2MV_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="install_2mv"):
        pipeline.reconstruct(IMAGES)


@pytest.mark.parametrize(
    "images",
    [{}, {"front": DATA / "front.png"}, {**IMAGES, "bottom": DATA / "top.png"}],
)
def test_require_sides(images):
    with pytest.raises(ValueError, match="front"):
        pipeline.reconstruct(images)


def test_masks_and_dimensions():
    with pytest.raises(ValueError, match="Mask without"):
        pipeline.reconstruct(IMAGES, masks={"top": DATA / "top.png"})
    bad = np.zeros((32, 32, 4), dtype=np.uint8)
    bad[2:-2, 2:-2, 3] = 255
    with pytest.raises(ValueError, match="equal size"):
        pipeline.reconstruct({**IMAGES, "right": bad})


@pytest.mark.parametrize("flag", ["--cpu", "--model", "--depth-source", "--da3-model"])
def test_removed_options(flag, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(
            [
                "build",
                "front",
                "--left",
                "l",
                "--right",
                "r",
                "--back",
                "b",
                "-o",
                str(tmp_path / "test.glb"),
                flag,
            ]
        )
    assert "unrecognized arguments" in capsys.readouterr().err
