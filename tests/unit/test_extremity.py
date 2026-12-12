from itertools import permutations

import numpy as np
import pytest
import trimesh

from viewsculpt.inputs.images import View
from viewsculpt.mesh import Mesh
from viewsculpt.mesh.surface import conflicts
from viewsculpt.refinement.extremity import repair

pytest.importorskip("manifold3d")
pytest.importorskip("igl")


@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("direction", [-1, 1])
def test_recover_occluded_shaft(order, direction):
    block = trimesh.creation.box(extents=[48, 56, 44])
    block.apply_translation([0, 0, -12])
    arm = trimesh.creation.cylinder(
        radius=2.3, segment=[[0, 0, 8], [16, 7, 53]], sections=32
    )
    full = trimesh.boolean.union([block, arm], engine="manifold")

    def mesh(m):
        mat = np.diag([1, 1, direction])[:, order]
        faces = m.faces if np.linalg.det(mat) > 0 else m.faces[:, ::-1]
        return Mesh(m.vertices @ mat / 64, np.ascontiguousarray(faces))

    obj = mesh(block)
    truth = mesh(full)

    def inputs(m):
        return [
            View(k, None, np.isfinite(m.render(k, 128)[0]))
            for k in ("front", "left", "back", "right", "top")
        ]

    views = inputs(truth)
    fixed, changes = repair(obj, views)
    assert len(changes) == 1
    assert not len(conflicts(fixed.vertices, fixed.faces)[0])
    for a, b, c in zip(views, inputs(obj), inputs(fixed)):
        assert np.count_nonzero(a.mask ^ c.mask) <= np.count_nonzero(a.mask ^ b.mask)

    def error(m):
        return sum(
            np.count_nonzero(
                np.isfinite(truth.render(k, 128)[0]) ^ np.isfinite(m.render(k, 128)[0])
            )
            for k in (27, 71, 138, -37, -105, -169)
        )

    assert error(fixed) < 0.25 * error(obj)
    assert repair(truth, views)[1] == []
    # A lone inconsistent mask is insufficient evidence.
    inconsistent = inputs(obj)
    inconsistent[0] = views[0]
    assert repair(obj, inconsistent)[1] == []
