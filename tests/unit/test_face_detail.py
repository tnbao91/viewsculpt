import numpy as np
import pytest

from viewsculpt.inputs.images import View
from viewsculpt.refinement.face_detail import opening, print_patch, recess


def test_ink():
    field = np.tile([170, 120, 52], (512, 1))
    field[:40] = 20
    assert print_patch(field)
    field[:40] = [85, 60, 26]
    assert not print_patch(field)
    field[:40] = 0
    assert not print_patch(field)
    field[:160] = 20
    assert not print_patch(field)


def panel():
    p = np.array([0.0, 0.0, 0.0, 53.0, 29.0, 8.0, 4.0, 0.32, 0.0])
    vs = [
        View(name, np.zeros((128, 128, 3), dtype=np.uint8), np.ones((128, 128), bool))
        for name in ["front", "left", "back", "right", "top"]
    ]
    return p, vs


def test_hole():
    p, vs = panel()
    vs[0].mask[48:80, 38:98] = False
    assert opening(p, vs, 110) is None
    vs[2].mask[:] = vs[0].mask[:, ::-1]
    center, half = opening(p, vs, 110)
    assert center[0] == pytest.approx(4 / np.cos(0.32))
    assert 2 * half[0] * np.cos(0.32) - 24 * np.sin(0.32) == pytest.approx(60)
    assert half[1] == 16
    vs[0].mask[48:60, 38:42] = True
    vs[2].mask[:] = vs[0].mask[:, ::-1]
    assert opening(p, vs, 110) is None


def test_recess_requires_side_evidence():
    p, vs = panel()
    vs[0].rgb[48:80, 28:92] = 150
    assert recess(p, vs) is None
    vs[1].rgb[48:80, 80:85] = 135
    center, half = recess(p, vs)
    assert 4 < 12 - (center[2] - half[2]) < 7
    vs[1].rgb[:, 80:85] = 135
    assert recess(p, vs) is None


def test_exposed_base():
    from viewsculpt.geometry.round_profile import foot, solid
    from viewsculpt.mesh import Mesh

    p = np.array([0.0, 30.0, 0.0, 73.0, 32.0, 8.0, 7.0, 0.4, 0.0])
    q = np.array([0.0, -74.0, 0.0, 51.0, 2.5, 27.0, 4.0, 0.4, 0.0])
    objects = [solid(r) for r in (p, q)]
    vs = []
    for name in ["front", "left", "back", "right", "top"]:
        masks = [
            np.isfinite(Mesh(o.vertices / 96, o.faces).render(name, 192)[0])
            for o in objects
        ]
        vs.append(View(name, np.zeros((192, 192, 3), np.uint8), masks[0] | masks[1]))
    fitted = foot(vs, p, 160)
    assert fitted is not None
    np.testing.assert_allclose(fitted[3:6] + fitted[6], q[3:6] + q[6], atol=1)
    vs[-1].mask[:] = False
    assert foot(vs, p, 160) is None


@pytest.mark.parametrize("pitch", [-0.17, 0.13])
def test_tilted_aperture(pitch):
    p, vs = panel()
    p[8] = pitch
    cy, cp = np.cos(p[7:])
    sy, sp = np.sin(p[7:])
    y, x = np.indices((128, 128))
    visible = np.ones_like(x, dtype=bool)
    for depth in [-12, 12]:
        local_y = (63.5 - y + sp * depth) / cp
        local_x = (x - 63.5 + sy * (sp * local_y + cp * depth)) / cy
        visible &= (abs(local_x - 3) < 28) & (abs(local_y + 2) < 17)
    vs[0].mask[visible] = False
    vs[2].mask[:] = vs[0].mask[:, ::-1]
    center, half = opening(p, vs, 110)
    np.testing.assert_allclose(center, [3, -2, 0], atol=0.6)
    np.testing.assert_allclose(half[:2], [28, 17], atol=0.6)


def test_side_wall_with_gradual_falloff():
    p, vs = panel()
    vs[0].rgb[48:80, 28:92] = 150
    vs[1].rgb[48:80, 75:86] = np.array([85, 115, 105, 77, 49, 20, 16, 11, 8, 6, 3])[
        None, :, None
    ]
    center, half = recess(p, vs)
    assert 10 < 12 - (center[2] - half[2]) < 13
    vs[1].rgb[48:80, 80:86] = 0
    assert recess(p, vs) is None


@pytest.mark.parametrize("gain", [1.0, 0.45])
def test_asymmetric_lighting_and_print(gain):
    p, vs = panel()
    front, side = vs[:2]
    front.rgb[:] = int(130 * gain)
    front.rgb[48:80, 28:92] = int(100 * gain)
    front.rgb[47, 28:92] = int(115 * gain)
    side.rgb[48:80, 80:85] = int(73 * gain)
    q = recess(p, vs)
    assert q is not None
    center, half = q
    assert 5 < 12 - center[2] + half[2] < 7
    # A uniformly printed rectangle covers the full projected width.
    side.rgb[48:80, 64:85] = int(73 * gain)
    assert recess(p, vs) is None


@pytest.mark.parametrize("pitch", [0.13, -0.16])
def test_recess_tilt(pitch):
    p, vs = panel()
    p[8] = pitch
    cy, cp = np.cos(p[7:])
    sy, sp = np.sin(p[7:])
    y, x = np.indices((128, 128))
    height = (63.5 + 12 * sp - y) / cp
    fx = x - 63.5 + sy * sp * height + sy * cp * 12
    right = 63.5 + sy * 31 + cy * sp * height + cy * cp * 12
    vs[0].rgb[(abs(height) < 16) & (abs(fx) < 31 * cy)] = 160
    vs[1].rgb[(abs(height) < 16) & (x < right) & (x > right - 7 * cy / cp)] = 140
    center, half = recess(p, vs)
    np.testing.assert_allclose(center[:2], 0, atol=1)
    np.testing.assert_allclose(half[:2], [31, 16], atol=1)
    assert abs(12 - center[2] + half[2] - 7) < 1


def test_missing_vertical_edge_requires_corresponding_corners():
    p, vs = panel()
    # The right rim is invisible except where the two horizontal rims end.
    a = vs[0].rgb
    a[:] = 115
    a[48:80, 28:32] = 65
    a[48:50, 28:92] = 56
    a[78:80, 28:92] = 160
    vs[1].rgb[:] = 90
    vs[1].rgb[48:80, 79:86] = 158
    center, half = recess(p, vs)
    assert abs(half[0] * np.cos(p[7]) - 32) < 2
    assert 5 < 12 - center[2] + half[2] < 9
    a[78:80, 79:92] = 115
    assert recess(p, vs) is None


def test_missing_horizontal_rim():
    p, vs = panel()
    a = vs[0].rgb
    a[:] = 85
    a[48:80, 28:32] = 155
    a[78:80, 28:92] = 135
    vs[1].rgb[:] = 75
    vs[1].rgb[48:80, 79:86] = 158
    center, half = recess(p, vs)
    assert abs(half[1] - 16) < 2
    assert 5 < 12 - center[2] + half[2] < 9
    vs[1].rgb[:, 79:86] = 158
    assert recess(p, vs) is None


def test_shadow_splits_inner_wall():
    p, vs = panel()
    vs[0].rgb[48:80, 28:92] = 150
    # The shaded end of the wall matches the outer face, while the floor
    # remains brighter. Only a short highlight is visible from the lip.
    vs[1].rgb[48:80, 64:75] = 110
    vs[1].rgb[48:80, 81:86] = 80
    center, half = recess(p, vs)
    assert 10 < 12 - center[2] + half[2] < 13
