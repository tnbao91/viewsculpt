"""Concentric cavity correction must preserve the outer shell."""

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, basin
from viewsculpt.inputs.images import View


def shell(loss):
    a = np.linspace(0, np.pi / 2, 80)
    b = a[::-1]
    line = np.vstack(
        (
            np.column_stack([0.72 * np.sin(a), -0.72 * np.cos(a)]),
            np.column_stack([0.55 * np.sin(b), -(0.55 - loss) * np.cos(b)]),
        )
    )
    obj = trimesh.creation.revolve(line, sections=140)
    v = obj.vertices[:, [0, 2, 1]].copy()
    v[:, 2] *= -1
    v[:, 1] += 0.25
    return Mesh(v, obj.faces.copy())


def inputs():
    m = shell(0)
    result = []
    for name in ("front", "left", "right", "back", "top"):
        d, N = m.render(name, 160)
        image = 60 + np.maximum(0, N @ [-82.0, -34.0, 108.0]) + N[:, :, 2] * 10
        result.append(
            View(name, np.repeat(image[:, :, None], 3, axis=2), np.isfinite(d))
        )
    return result


def test_cavity_recovery():
    pytest.importorskip("igl")
    m = shell(0.14)
    b, info = basin.checked(m, inputs())
    assert info["selected"]
    assert abs(b.render("top", 160)[0][80, 80] + 24) < 1.5
    for key in ["front", "left", "right", "back", "bottom"]:
        np.testing.assert_allclose(
            m.render(key, 160)[0], b.render(key, 160)[0], atol=0.05
        )


def test_abstain_on_correct_depth():
    with pytest.raises(ValueError, match="depth deficit"):
        basin.recover(shell(0), inputs())


def test_abstain_on_uniform_material_without_contrast():
    vs = inputs()
    vs[-1].rgb.fill(128)
    with pytest.raises(ValueError, match="contrast"):
        basin.recover(shell(0.12), vs)


def test_requires_side_and_top_evidence():
    vs = inputs()
    with pytest.raises(ValueError, match="five"):
        basin.outline(vs[:-1])
    vs[1].mask[:] = False
    with pytest.raises(ValueError, match="Missing side"):
        basin.outline(vs)


def test_rejects_rectangular_opening():
    vs = inputs()
    vs[-1].mask[:] = True
    with pytest.raises(ValueError, match="Noncircular"):
        basin.outline(vs)


def test_exterior_validation(monkeypatch):
    pytest.importorskip("igl")
    m = shell(0.14)
    monkeypatch.setattr(
        basin, "recover", lambda m, vs: (Mesh(m.vertices + [0, 0.04, 0], m.faces), {})
    )
    with pytest.raises(ValueError, match="silhouette|Exterior"):
        basin.checked(m, inputs())
