"""Recover thin regions lost when opposing depth estimates disagree."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from skimage.measure import marching_cubes


def recover(field, hull, pairs, verts, faces, *, update_field=False):
    """Only act on missing rays well inside the mutually visible silhouette."""
    info = dict(missing=0, accepted=False)
    gain = None
    for axis, caps in pairs.items():
        if len(caps) != 2:
            continue
        rays = hull.any(axis)
        peak = np.where(hull, field, -4).max(axis)
        depth = nd.distance_transform_edt(rays)
        seed = (peak <= 0) & (depth > 5)
        if not seed.any():
            continue
        info["missing"] += int(seed.sum())
        # Work in the positive camera's depth frame. Restrict the correction
        # to a band around the midpoint, even if the field is truncated.
        c, z = caps[1]
        d, _ = caps[-1]
        distance = abs(z - (c - d) / 2)
        near = nd.distance_transform_edt(~seed)
        target = np.minimum(4, depth * 0.65)
        ramp = np.clip((8 - near) / 6, 0, 1) * (peak < 2)
        add = np.expand_dims(ramp, axis) * np.maximum(
            0, np.expand_dims(target, axis) - distance * 0.65 - field
        )
        if gain is None:
            gain = np.zeros_like(field)
        np.maximum(gain, np.where(hull & (distance < 7), add, 0), out=gain)
    if gain is None:
        return verts, faces, info
    trial = field + nd.gaussian_filter(gain, 1.5)
    trial[~hull] = field[~hull]
    for axis in range(3):
        np.swapaxes(trial, 0, axis)[[0, -1]] = -1
    v, f, *_ = marching_cubes(trial, 0, allow_degenerate=False)
    tm = trimesh.Trimesh(v, f, process=False)
    before = trimesh.Trimesh(verts, faces, process=False)
    info.update(before=int(before.euler_number), candidate=int(tm.euler_number))
    if (
        not tm.is_watertight
        or tm.body_count != 1
        or tm.euler_number < before.euler_number
    ):
        return verts, faces, info
    if update_field:
        field[:] = trial
    info["accepted"] = True
    return v, f, info


def reconnect(field, hull):
    """Local rescue when two perpendicular projections agree on missing material."""
    n = len(field)
    solid = field > 0
    labels, count = nd.label(solid)
    if count != 2:
        raise ValueError("Need exactly two detached components")
    sizes = np.bincount(labels.ravel())[1:]
    idx = sizes.argmin() + 1
    if sizes.min() > 0.15 * sizes.sum():
        raise ValueError("Ambiguous large components")
    reach = nd.binary_dilation(labels == idx, iterations=n // 6)
    votes = np.zeros_like(field, dtype=np.uint8)
    for axis in range(3):
        missing = hull.any(axis) & ~solid.any(axis)
        blobs, _ = nd.label(missing)
        area = np.bincount(blobs.ravel())
        use = missing & (area[blobs] > n * 0.1)
        votes += np.expand_dims(
            nd.binary_dilation(use, iterations=max(1, round(n / 64))), axis
        )
    mask = reach & hull & (votes >= 2)
    if not mask.any():
        raise ValueError("No independent evidence for connection")
    # Distance is truncated to three cells. Erosion avoids two full EDTs on 512³.
    add = np.zeros_like(field)
    for sign, region in ((1, mask), (-1, ~mask)):
        layer = region
        for step in range(3):
            add[layer] += sign
            if step < 2:
                layer = nd.binary_erosion(layer, structure=np.ones((3, 3, 3), bool))
    gain = np.maximum(0, nd.gaussian_filter(add, 0.95) - field)
    trial = field + nd.gaussian_filter(gain, 0.65) * hull
    for axis in range(3):
        np.swapaxes(trial, 0, axis)[[0, -1]] = -1
    # Only keep proposed material contiguous with both original bodies.
    connected, _ = nd.label(trial > 0)
    group = connected.flat[solid.argmax()]
    if group == 0 or np.any(connected[solid] != group):
        raise ValueError("The proposed material does not span the gap")
    trial[(connected != 0) & (connected != group)] = -1
    keep = trial > 0
    added = int((keep & ~solid).sum())
    recovered = [int((keep.any(i) & ~solid.any(i)).sum()) for i in range(3)]
    if (
        added > 0.05 * sizes.sum()
        or nd.label(keep)[1] != 1
        or sum(v >= max(3, n // 20) for v in recovered) < 2
    ):
        raise ValueError("Unsupported connection")
    before_v, before_f, *_ = marching_cubes(field, 0, allow_degenerate=False)
    before = trimesh.Trimesh(before_v, before_f, process=False)
    trial = np.copysign(np.maximum(abs(trial), 0.002), trial)
    v, f, *_ = marching_cubes(trial, 0, allow_degenerate=False)
    after = trimesh.Trimesh(v, f, process=False)
    if (
        before.body_count != 2
        or after.body_count != 1
        or not after.is_watertight
        or after.euler_number != before.euler_number - 2
    ):
        raise ValueError("Connection changes the number of tunnels")
    return v, f, dict(added=added, recovered_pixels=recovered)
