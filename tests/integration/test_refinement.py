import json
import subprocess

import numpy as np
import pytest
import research_pipeline as pipeline

from viewsculpt import Mesh
from viewsculpt.evaluation.diagnostics import surface_checks
from viewsculpt.refinement.silhouette import observations, refine, safe_step


def square(shift=0):
    mask = np.zeros((48, 48), bool)
    mask[8:40, 8 + shift : 40 + shift] = True
    return mask


def triangle():
    return Mesh(
        np.array([[-1.0, -1, 0], [1, -1, 1], [0, 1, -1]]), np.array([[0, 1, 2]])
    )


def test_backprojection_and_depth():
    ref = square()
    z = np.where(square(2), 1.0, -np.inf)
    m, vote = observations("front", ref, z)
    assert m["missing_px"] == m["extra_px"] == 64
    assert m["edge_p95_px"] == 2
    assert np.mean(vote[1][:, 0]) < 0
    assert np.all(vote[1][:, 2] == 0)
    metrics = surface_checks(np.zeros((48, 48, 3)), ref, z, None, z + 5)
    assert metrics["relative_depth_mae_px"] == 0
    assert surface_checks(None, ref, z, None)["relative_depth_mae_px"] is None
    assert observations("front", ref, np.full_like(z, -np.inf))[1] is None


def test_inverted_or_degraded_step_rejected():
    m = triangle()
    assert safe_step(m, -100 * m.vertices * np.array([1, 0, 0])) is None

    def render(candidate, name):
        return np.where(square(1 if candidate is m else 3), 0.0, -np.inf), None

    winner, _, trace = refine(m, {"front": square()}, render, 4)
    assert winner is m and not trace[-1]["accepted"]


@pytest.mark.parametrize(
    "shifts,winner,stop",
    [
        ([3, 0], 43, "target_reached"),
        ([0], 42, "target_reached"),
        ([3, 1, 2], 43, "attempt_limit"),
        ([1, None], 42, "worker_failed"),
    ],
)
def test_seed_selection(monkeypatch, shifts, winner, stop, tmp_path):
    inputs = {
        k: np.dstack(
            [np.ones((48, 48, 3), dtype=np.uint8), square().astype(np.uint8) * 255]
        )
        for k in pipeline.SIDES
    }
    calls = []

    def fake(folder, model_dir, seed):
        calls.append(seed)
        assert sorted(p.stem for p in folder.iterdir()) == sorted(pipeline.SIDES)
        if shifts[seed - 42] is None:
            raise subprocess.CalledProcessError(1, "worker")
        mesh = triangle()
        mesh.vertices[0, 2] = seed
        return mesh, {"seed": seed}

    from contextlib import contextmanager

    @contextmanager
    def fake_renderer(n):
        def render(mesh, name):
            shift = shifts[int(mesh.vertices[0, 2]) - 42]
            return np.where(square(shift), 0.0, -np.inf), None

        yield render

    monkeypatch.setattr(pipeline, "renderer", fake_renderer)
    monkeypatch.setattr(pipeline, "generate", fake)
    monkeypatch.setattr(pipeline, "align", lambda m, _: (m, {}))
    result = pipeline.reconstruct(inputs, refine_steps=0)
    assert calls == list(range(42, 42 + len(shifts)))
    assert result.mesh.vertices[0, 2] == winner
    assert result.original.vertices[0, 2] == 42
    assert result.report["stop_reason"] == stop
    result.save(tmp_path / "out.glb")
    assert (tmp_path / "out.original.glb").is_file()
    assert json.loads((tmp_path / "out.json").read_text())["selected_seed"] == winner


@pytest.mark.parametrize(
    "options",
    [
        {"attempts": 4},
        {"refine_steps": -1},
        {"target_min": 0.99, "target_mean": 0.9},
        {"fit_top": True},
        {"seed": -1},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        pipeline.reconstruct(dict.fromkeys(pipeline.SIDES), **options)


def test_top_is_opt_in_and_never_sent_to_model(monkeypatch):
    from contextlib import contextmanager

    images = {
        k: np.dstack([np.zeros((48, 48, 3), np.uint8), square().astype(np.uint8) * 255])
        for k in (*pipeline.SIDES, "top")
    }
    calls = []

    def generate(folder, model_dir, seed):
        assert not (folder / "top.png").exists()
        calls.append(seed)
        return triangle(), {}

    @contextmanager
    def renderer(n):
        yield lambda mesh, name: (
            np.where(square(4 if name == "top" else 0), 0.0, -np.inf),
            None,
        )

    monkeypatch.setattr(pipeline, "generate", generate)
    monkeypatch.setattr(pipeline, "renderer", renderer)
    check = pipeline.reconstruct(images, refine_steps=0)
    assert check.report["silhouette_passed"] and calls == [42]
    fit = pipeline.reconstruct(images, fit_top=True, refine_steps=0, attempts=2)
    assert not fit.report["silhouette_passed"] and calls == [42, 42, 43]
    assert fit.report["validation_views"] == []
    assert fit.report["diagnostics"]["top"]["largest_gap"]["surface_xyz"]


def test_accepted_step_preserves_faces():
    mesh = triangle()

    def render(candidate, name):
        return np.where(square(2 if candidate is mesh else 0), 0.0, -np.inf), None

    winner, metrics, history = refine(mesh, {"front": square()}, render, 2)
    assert winner is not mesh and winner.faces is mesh.faces
    assert metrics["min_iou"] == 1 and len(history) == 2


@pytest.mark.parametrize("shift", [0, 4])
def test_report_only_cli(monkeypatch, tmp_path, shift):
    from contextlib import contextmanager
    from pathlib import Path

    from research_build import main

    from viewsculpt.inputs.images import load

    data = Path(__file__).resolve().parents[1] / "fixtures/otter"
    masks = {name: load(data / f"{name}.png")[1] for name in (*pipeline.SIDES, "top")}
    calls = []

    def generate(folder, model_dir, seed):
        calls.append(seed)
        return triangle(), {}

    @contextmanager
    def renderer(n):
        yield lambda mesh, name: (
            np.where(np.roll(masks[name], shift, axis=1), 0.0, -np.inf),
            None,
        )

    monkeypatch.setattr(pipeline, "generate", generate)
    monkeypatch.setattr(pipeline, "renderer", renderer)
    monkeypatch.setattr(
        pipeline, "refine", lambda *a, **k: pytest.fail("Unexpected refinement")
    )
    target = tmp_path / "check.glb"
    args = [
        "build",
        str(data / "front.png"),
        "--report-only",
        "--seed",
        "7",
        "--attempts",
        "3",
        "--refine-steps",
        "5",
        "-o",
        str(target),
    ]
    for name in ("back", "left", "right", "top"):
        args.extend(["--" + name, str(data / f"{name}.png")])
    main(args)
    assert calls == [7]
    report = json.loads(target.with_suffix(".json").read_text())
    assert report["report_only"] and report["stop_reason"] == "report_only"
    assert report["silhouette_passed"] is (shift == 0)
    assert set(report["diagnostics"]) == set(masks)
    assert len(report["attempts"]) == len(report["attempts"][0]["history"]) == 1
    assert not target.with_suffix(".original.glb").exists()
    expected, _ = pipeline.align(triangle(), masks)
    np.testing.assert_allclose(Mesh.load(target).vertices, expected.vertices, atol=1e-6)
