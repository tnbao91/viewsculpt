"""Alternative shell reconstruction and preservation of contradicting observations."""

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, shell
from viewsculpt.inputs.images import View


def vessel(depth):
    angle = np.linspace(0, np.arccos(0.06 / 0.69), 105)
    outer = np.column_stack([0.69 * np.sin(angle), 0.355 - 0.69 * np.cos(angle)])
    r = np.linspace(0.49, 0, 85)
    inner = np.column_stack([r, 0.295 - depth * (1 - (r / 0.49) ** 2.25)])
    top = np.column_stack(
        [np.linspace(outer[-1, 0], 0.49, 25)[1:-1], np.full(23, 0.295)]
    )
    tm = trimesh.creation.revolve(np.vstack([outer, top, inner]), sections=144)
    v = tm.vertices[:, [0, 2, 1]].copy()
    v[:, 2] *= -1
    return Mesh(v, tm.faces.copy())


def photos(o):
    vs = []
    for k in ["front", "left", "back", "right", "top"]:
        d, N = o.render(k, 192)
        gray = 76 + np.maximum(0, N @ [-67.0, 48.0, 76.0]) + 12 * N[:, :, 2]
        vs.append(View(k, np.repeat(gray[:, :, None], 3, axis=2), np.isfinite(d)))
    return vs


def test_new_shell_is_closed():
    o = vessel(0.375)
    candidate, _, _ = shell.candidate(photos(o))
    tm = trimesh.Trimesh(candidate.vertices, candidate.faces, process=False)
    assert tm.is_volume and tm.euler_number == 2
    assert abs(candidate.render("top", 192)[0][96, 96] + 0.080 * 96) < 2


def test_surface_evidence_veto():
    vs = photos(vessel(0.375))
    vs[0].rgb[84:98, 86:106] = 12
    with pytest.raises(ValueError, match="projection"):
        shell.rebuild(vessel(0.23), vs)


def test_no_vertex_color_loss():
    m = vessel(0.25)
    m.colors = np.ones_like(m.vertices)
    with pytest.raises(ValueError, match="colors"):
        shell.rebuild(m, [])


def test_preserve_protrusions():
    vs = photos(vessel(0.375))
    vs[0].mask[83:92, 145:170] = True
    with pytest.raises(ValueError):
        shell.candidate(vs)
