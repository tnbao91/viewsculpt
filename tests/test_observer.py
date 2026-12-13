import hashlib
import json
from contextlib import contextmanager

import numpy as np
import pytest
import trimesh
from PIL import Image

from viewsculpt.cli import main
from viewsculpt.evaluation import observer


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
