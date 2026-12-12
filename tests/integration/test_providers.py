from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import research_pipeline as pipeline
import research_providers as providers

from viewsculpt import Mesh

DATA = Path(__file__).resolve().parents[1] / "fixtures/otter"
IMAGES = {p.stem: p for p in DATA.glob("*.png")}


def test_projection_mirrors_opposites_and_preserves_holes():
    mask = np.zeros((40, 40), bool)
    mask[3:31, 5:27] = True
    mask[14:18, 10:16] = False
    masks = {
        "front": mask,
        "back": mask[:, ::-1],
        "left": mask.T,
        "right": mask.T[:, ::-1],
        "top": mask,
    }
    views = providers.profiles(masks, False)
    assert set(views) == {"front", "side"}
    np.testing.assert_array_equal(views["front"], mask)
    np.testing.assert_array_equal(views["side"], mask.T)
    assert "holes=[[" in providers.polygon(mask)
    mask[35, 35] = True
    with pytest.raises(ValueError, match="connected"):
        providers.polygon(mask)


@pytest.mark.parametrize("backend", ["sculta", "img2threejs"])
def test_missing_tool_never_falls_back(monkeypatch, tmp_path, backend):
    monkeypatch.setenv("VIEWSCULPT_PROVIDERS_DIR", str(tmp_path))
    monkeypatch.setattr(
        pipeline, "generate", lambda *args: pytest.fail("unexpected 2mv")
    )
    with pytest.raises(FileNotFoundError, match="install_geometry.sh"):
        pipeline.reconstruct(IMAGES, backend=backend)


@pytest.mark.parametrize("backend", ["sculta", "img2threejs"])
@pytest.mark.parametrize("report_only", [False, True])
def test_deterministic_provider(monkeypatch, backend, report_only):
    calls = []

    def build(name, folder, masks, fit_top):
        calls.append((name, fit_top))
        return Mesh(
            np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
            np.array([[0, 1, 2]]),
        ), {}

    @contextmanager
    def renderer(n):
        yield lambda mesh, name: (np.zeros((n, n)), None)

    monkeypatch.setattr(pipeline, "geometry", build)
    monkeypatch.setattr(pipeline, "renderer", renderer)
    result = pipeline.reconstruct(
        IMAGES,
        backend=backend,
        fit_top=True,
        report_only=report_only,
        refine_steps=0,
        attempts=3,
    )
    assert calls == [(backend, not report_only)]
    assert result.report["backend"] == backend
    assert result.report["selected_seed"] is None
    assert len(result.report["attempts"]) == 1
    assert result.report["stop_reason"] == (
        "report_only" if report_only else "deterministic_backend"
    )
    assert ("top" in result.report["views"]) != report_only
    assert "top" in result.report["diagnostics"]


def test_reject_backend_mismatch():
    with pytest.raises(ValueError, match="Unknown backend"):
        pipeline.reconstruct(IMAGES, backend="unknown")
    with pytest.raises(ValueError, match="model_dir"):
        pipeline.reconstruct(IMAGES, backend="sculta", model_dir=DATA)
