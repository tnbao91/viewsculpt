import numpy as np

from viewsculpt.geometry.curved_parts import compatible


def test_topology_preserved():
    x, y, z = np.indices((64,) * 3) - 32
    field = (24 - np.maximum.reduce([abs(x), abs(y), abs(z)])).astype("f") + 0.5
    assert compatible(field, field - 0.1)
    # A tiny tunnel passes the area threshold but changes genus.
    tunnel = np.minimum(field, np.hypot(x, z) - 2.1)
    assert not compatible(field, tunnel)
    isolated = field.copy()
    isolated[2, 2, 2] = 1
    assert not compatible(field, isolated)
    # Same topology, excessive silhouette loss.
    assert not compatible(field, field - 3)


def test_overlap_mapping():
    from viewsculpt.geometry.paired_posts import align

    base = np.array([[16, 21], [45, 50], [52, 57], [89, 95]])
    joined = np.array([[17, 22], [46, 57], [90, 96]])
    assert align(base, joined).tolist() == [0, 1, 1, 2]
    assert align(base, joined + 20) is None
    assert align(base, joined[:2]) is None
