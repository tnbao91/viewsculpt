from itertools import product

import numpy as np
import pytest
import trimesh

from viewsculpt.geometry.contour import errors
from viewsculpt.inputs.images import View
from viewsculpt.mesh import Mesh
from viewsculpt.refinement.planar import planes, preserve_markings, supported


def fixture():
    obj = trimesh.creation.box(extents=[1.25, 1, 0.75])
    obj = obj.subdivide().subdivide().subdivide().subdivide().subdivide()
    m = Mesh(obj.vertices.copy(), obj.faces)
    vs = [
        View(
            k, np.full((128, 128, 3), 140, dtype="u1"), np.isfinite(m.render(k, 128)[0])
        )
        for k in ("front", "left", "back", "right", "top")
    ]
    return m, vs


def test_six_distinct_signed_planes():
    _, vs = fixture()
    for ax, s in product(range(3), [-1, 1]):
        assert [a for a, _ in supported(vs, ax, s)] == [s * [40, 32, 24][ax]]


def test_single_projection_inadequate():
    _, vs = fixture()
    assert not list(supported(vs[:1], 0, 1))


def test_preserve_relief_inside_edge_loop():
    _, vs = fixture()
    vs[0].rgb[50:78, 50:78] = 70
    vs[0].rgb[55:73, 55:73] = 140
    p = np.array([[0.0, 0, 23], [24, 0, 23]])
    gate = preserve_markings(vs, 2, 1, np.array([[-40, 40], [-32, 32], [-24, 24]]), p)
    assert np.array_equal(gate, [0, 1])


def test_reduce_ripples_without_mask_changes():
    pytest.importorskip("igl")
    m, vs = fixture()
    v = m.vertices
    face = (v[:, 2] == 0.375) & (abs(v[:, 0]) < 0.53) & (abs(v[:, 1]) < 0.43)
    v[face, 2] -= (1 + 0.5 * np.sin(v[face, 0] * 23)) / 64
    b, info = planes(m, vs)
    assert info and np.array_equal(b.faces, m.faces)
    assert np.mean(abs(b.vertices[face, 2] - 0.375)) < 0.001
    assert not any(x.any() for x in errors(b, vs))


def test_no_isolated_underside_without_visible_support():
    pytest.importorskip("igl")
    m, vs = fixture()
    for q in vs:
        q.rgb[::2] = 0
        q.rgb[1::2] = 250
    m.vertices[m.vertices[:, 1] == -0.5, 1] += 0.5 / 64
    b, info = planes(m, vs)
    assert not info and b is m
