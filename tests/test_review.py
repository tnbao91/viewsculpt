"""Review regressions using synthetic masks and a mesh with a missing handle."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, View


@pytest.fixture
def reviewer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import review_glb

    return review_glb


def test_projected_hole(reviewer):
    solid = np.zeros((96, 96), bool)
    solid[5:-5, 5:-5] = True
    ring = solid.copy()
    ring[40:46, 10:16] = False
    match = reviewer.compare_masks(ring, ring)
    assert match["gaps"][0]["best_hole_iou"] == 1
    failed = reviewer.compare_masks(ring, solid)
    assert failed["iou"] > 0.99 and failed["gaps"][0]["filled_fraction"] == 1
    lost = ring.copy()
    lost[41:45, 0:11] = False
    open_gap = reviewer.compare_masks(ring, lost)
    assert (
        open_gap["candidate_holes"] == 0 and open_gap["gaps"][0]["filled_fraction"] == 0
    )


def test_watertight_is_not_visual_match(reviewer):
    t = trimesh.creation.box(extents=[1, 1, 1])
    obj = Mesh(t.vertices.copy(), t.faces.copy())
    mask = np.isfinite(obj.render("front", 96)[0])
    mask[43:53, 43:53] = False
    report = reviewer.review(
        obj, [View("front", np.zeros((96, 96, 3), np.uint8), mask)]
    )
    assert report["watertight"] and report["components"] == 1
    assert "front projected holes differ" in report["warnings"]


def test_outer_spans_use_mirrored_back(reviewer):
    mask = np.zeros((48, 48), bool)
    mask[:, 3:8] = mask[:, 15:32] = mask[:, 39:44] = True
    z = np.where(mask, 2.0, -np.inf)
    b = np.where(mask, 3.0, -np.inf)
    b[:, 39:44] = 13.0
    stats = reviewer.profiles(z, b[:, ::-1], mask)
    assert stats["image_left"] == 1 and stats["image_right"] == 3
    assert stats["rows"] == [48, 48]


def test_visible_support_axes(reviewer):
    from weighted_audit import observed_axes

    views = [View(k, None, None) for k in ["front", "left", "back"]]
    assert observed_axes(views[0], views) == (0,)
    assert observed_axes(views[1], views) == (1,)
    views.append(View("top", None, None))
    assert all(observed_axes(v, views) == (0, 1) for v in views)
