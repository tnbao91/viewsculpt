import json

import numpy as np
import pytest
import trimesh

from viewsculpt import evaluate
from viewsculpt.cli import main
from viewsculpt.evaluation.metrics import silhouette
from viewsculpt.views import ROT, load


def test_geometry_keeps_scene_transform(tmp_path):
    scene = trimesh.Scene()
    transform = trimesh.transformations.translation_matrix([4, 5, 6])
    scene.add_geometry(trimesh.creation.box(), transform=transform)
    model = tmp_path / "box.glb"
    scene.export(model)
    report = evaluate(model)
    assert report["bounds"] == [[3.5, 4.5, 5.5], [4.5, 5.5, 6.5]]
    assert report["geometry"] == dict(
        surface_area=6, zero_area_faces=0, boundary_edges=0, nonmanifold_edges=0
    )
    assert report["renderer"] is None and report["quality"] is None


def test_open_surface(tmp_path):
    model = tmp_path / "triangle.glb"
    trimesh.Trimesh(vertices=np.eye(3), faces=[[0, 1, 2]]).export(model)
    assert evaluate(model)["geometry"]["boundary_edges"] == 3


def test_alpha_and_uniform_background_agree():
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 6:26] = True
    rgb = np.full((32, 32, 3), 230, dtype=np.uint8)
    rgb[mask] = [12, 90, 150]
    rgba = np.dstack((rgb, mask.astype("uint8") * 255))
    rgba[~mask, :3] = 0
    for image in (rgb, rgba):
        np.testing.assert_array_equal(load(image)[1], mask)


@pytest.mark.parametrize("view", ROT)
def test_camera_frames_are_right_handed(view):
    matrix = ROT[view]
    np.testing.assert_array_equal(matrix @ matrix.T, np.eye(3))
    assert np.linalg.det(matrix) == 1


def test_offset_silhouette():
    mask = np.zeros((48, 48), dtype=bool)
    mask[8:40, 8:40] = True
    result = silhouette(mask, np.roll(mask, 2, axis=1))
    assert result["missing_px"] == result["extra_px"] == 64
    assert result["edge_p95_px"] == 2
    assert result["iou"] == pytest.approx(30 / 34)


@pytest.mark.parametrize("error", ["square", "Unknown view", "foreground"])
def test_invalid_images_rejected_before_render(tmp_path, error):
    model = tmp_path / "box.glb"
    trimesh.creation.box().export(model)
    image = np.zeros((32, 40, 4), dtype=np.uint8)
    if error != "foreground":
        image[8:24, 8:24, 3] = 255
    with pytest.raises(ValueError, match=error):
        evaluate(
            model, images={"unknown" if error == "Unknown view" else "front": image}
        )


@pytest.mark.metal
def test_metal_box_six_views_and_reference(tmp_path):
    model = tmp_path / "box.glb"
    trimesh.creation.box(extents=[1.0, 0.75, 0.5]).export(model)
    images = {}
    for name, matrix in ROT.items():
        w, h, _ = abs(matrix).astype(int) @ np.array([16, 12, 8])
        image = np.zeros((64, 64, 4), dtype=np.uint8)
        image[32 - h : 32 + h, 32 - w : 32 + w, 3] = 255
        images[name] = image
    result = evaluate(model, images=images, reference=model, angles=["front", 37])
    assert result["renderer"] == "Metal"
    assert result["quality"]["silhouette_passed"]
    assert result["quality"]["validation_views"] == ["bottom", "top"]
    assert all(view["iou"] == 1 for view in result["images"].values())
    for view in result["reference"].values():
        assert view["iou"] == 1 and view["depth_mae"] == 0


@pytest.mark.metal
def test_compare_cli_reports_depth_shift(tmp_path, capsys):
    original, shifted = tmp_path / "original.glb", tmp_path / "shifted.glb"
    box = trimesh.creation.box()
    box.export(original)
    box.apply_translation([0, 0, 0.125]).export(shifted)
    main(["compare", str(original), str(shifted), "--size", "64", "--angles", "front"])
    view = json.loads(capsys.readouterr().out)["front"]
    assert view["iou"] == 1
    assert view["depth_mae"] == pytest.approx(4)
    assert view["relative_depth_mae"] == pytest.approx(0)


@pytest.mark.metal
def test_mixed_sided_materials(tmp_path):
    scene = trimesh.Scene()
    for double, x in [(True, -0.5), (False, 0.5)]:
        plane = trimesh.Trimesh(
            vertices=[
                (-0.25, -0.25, 0),
                (0.25, -0.25, 0),
                (0.25, 0.25, 0),
                (-0.25, 0.25, 0),
            ],
            faces=[[0, 1, 2], [0, 2, 3]],
        )
        plane.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(doubleSided=double)
        )
        scene.add_geometry(
            plane, transform=trimesh.transformations.translation_matrix([x, 0, 0])
        )
    file = tmp_path / "mixed.glb"
    scene.export(file)
    front = np.zeros((64, 64, 4), dtype=np.uint8)
    front[24:40, 8:24, 3] = front[24:40, 40:56, 3] = 255
    back = front.copy()
    back[:, :32] = 0
    report = evaluate(file, images={"front": front, "back": back})
    assert report["triangles"] == 4
    assert report["geometry"]["surface_area"] == pytest.approx(0.5)
    assert report["images"]["front"]["iou"] == 1
    assert report["images"]["back"]["iou"] == 1
