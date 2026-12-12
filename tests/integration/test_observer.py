import hashlib
import json
import runpy
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from viewsculpt.cli import main
from viewsculpt.evaluation import observer

ROOT = Path(__file__).resolve().parents[2]


def test_only_read_final_file(tmp_path, monkeypatch):
    path = tmp_path / "final.glb"
    trimesh.creation.box().export(path)
    data = path.read_bytes()
    mask = np.zeros((32, 32), dtype=bool)
    mask[6:26, 6:26] = True
    Image.fromarray(mask).save(tmp_path / "front.png")
    report = tmp_path / "score.json"

    @contextmanager
    def renderer(size):
        assert size == 32
        yield lambda mesh, angle: (np.where(mask, 0.0, np.inf), None)

    monkeypatch.setattr(observer, "renderer", renderer)
    args = [
        "evaluate",
        str(path),
        "--images",
        str(tmp_path),
        "-o",
        str(report),
    ]
    main(args)
    result = json.loads(report.read_text())
    assert result["quality"]["score"] == 1
    assert result["quality"]["silhouette_passed"] is None
    assert result["sha256"] == hashlib.sha256(data).hexdigest()
    assert result["images"]["front"]["iou"] == 1
    assert path.read_bytes() == data
    with pytest.raises(SystemExit):
        main(args)
    assert observer.evaluate(path)["quality"] is None


def test_reject_generation_and_multiple_inputs():
    for args in [
        ["build"],
        ["evaluate", "one.glb", "two.glb", "--images", "."],
    ]:
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2


@pytest.mark.parametrize(
    ("provider", "source", "executable"),
    [
        ("2mv", [], "python"),
        ("sculta", ["sample.sculta"], "bash"),
        ("img2threejs", ["sample.ts", "createModel"], "node"),
    ],
)
@pytest.mark.parametrize(
    ("generation", "evaluation", "status"), [(0, 0, 0), (1, 0, 1), (0, 2, 3)]
)
def test_one_producer_then_observer(
    tmp_path, monkeypatch, provider, source, executable, generation, evaluation, status
):
    out = tmp_path / (provider + ".glb")
    calls = []

    def run(cmd, **kwargs):
        calls.append(Path(cmd[0]).name)
        if len(calls) == 1:
            if not generation:
                out.write_bytes(b"untouched")
            return subprocess.CompletedProcess(cmd, generation)
        assert cmd[1:3] == ["evaluate", out]
        assert out.read_bytes() == b"untouched"
        return subprocess.CompletedProcess(cmd, evaluation)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(
        sys, "argv", ["generate", provider, "images", *source, str(out)]
    )
    assert runpy.run_path(str(ROOT / "generate"))["main"]() == status
    assert calls == ([executable] if generation else [executable, "viewsculpt"])
    if not generation:
        assert out.read_bytes() == b"untouched"


def test_top_does_not_change_main_score():
    views = {
        name: dict(iou=1.0, edge_p95_px=0.0)
        for name in ("front", "left", "back", "right")
    }
    views["top"] = dict(iou=0.0, edge_p95_px=32.0)
    result = observer.quality(views, 32)
    assert result["silhouette_passed"] and result["score"] == 1.0
    assert result["validation_views"] == ["top"]
    views["front"]["iou"] = 0.92
    result = observer.quality(views, 32)
    assert result["score"] == pytest.approx(0.75 * 0.98 + 0.25 * 0.92)
    assert not result["silhouette_passed"]


def test_changed_file_aborts_report(tmp_path, monkeypatch):
    path = tmp_path / "final.glb"
    trimesh.creation.box().export(path)
    report = tmp_path / "quality.json"

    @contextmanager
    def renderer(size):
        def render(mesh, angle):
            path.write_bytes(b"concurrent writer")
            return np.full((size, size), np.inf), None

        yield render

    monkeypatch.setattr(observer, "renderer", renderer)
    with pytest.raises(SystemExit):
        main(["evaluate", str(path), "--reference", str(path), "-o", str(report)])
    assert not report.exists()


def test_no_overlap_has_no_depth_estimate():
    truth = np.full((16, 16), np.inf)
    truth[3:8, 3:8] = 0
    candidate = np.full_like(truth, np.inf)
    report = observer.compare_view((truth, None), (candidate, None))
    assert report == dict(
        status="no_overlap", iou=0, missing_px=25, extra_px=0, edge_p95_px=16
    )


def test_compare_renders_each_pair_in_turn(tmp_path, monkeypatch):
    path = tmp_path / "mesh.glb"
    trimesh.creation.box().export(path)
    calls = []

    @contextmanager
    def renderer(size):
        def render(mesh, angle):
            calls.append(angle)
            return np.full((size, size), np.inf), None

        yield render

    monkeypatch.setattr(observer, "renderer", renderer)
    report = observer.evaluate(path, reference=path, angles=("left", "37"), size=16)
    assert calls == ["left", "left", 37, 37]
    assert list(report["reference"]) == ["left", "37"]


def test_sculta_rejects_2mv_options(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate", "sculta", "images", "seal.sculta", "model.glb", "--seed", "4"],
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("unexpected generator launch")
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "generate"))["main"]()
    assert exc.value.code == 2
