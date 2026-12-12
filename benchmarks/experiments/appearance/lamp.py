"""Select a camera-relative light model using unseen spatial blocks."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

import numpy as np
from scipy import ndimage as nd

world = ContextVar("world", default=None)
_separate = ContextVar("separate", default=False)


@contextmanager
def policy(separate, axis=None):
    world_token = world.set(axis)
    token = _separate.set(separate)
    try:
        yield
    finally:
        _separate.reset(token)
        world.reset(world_token)


def split():
    return _separate.get()


def lights(mesh, views):
    from inverse import calibrate

    data = calibrate(mesh, views, True)
    return {v.name: row[-2:] for v, row in zip(views, data, strict=True)}


def at(light, name):
    return light[name] if isinstance(light, dict) else light


def select(mesh, views):
    from inverse import calibrate
    from lamp_world import consensus, fit_world

    held = []
    train = []
    for v in views:
        y, x = np.indices(v.mask.shape)
        test = (x // 12 + 2 * (y // 12)) % 4 == 0
        mask = v.mask & ~test
        if nd.binary_erosion(mask).sum() < 150:
            return dict(separate=False, reason="insufficient samples")
        train.append(replace(v, mask=mask))
        held.append(test & nd.binary_erosion(v.mask))
    with policy(False):
        shared = lights(mesh, train)
    with policy(True):
        data = calibrate(mesh, train, True)
    single = {v.name: row[-2:] for v, row in zip(train, data, strict=True)}
    direction = consensus(train, data)
    if direction is not None:
        fitted = fit_world(mesh, train, data, direction)
        common = {v.name: row[-2:] for v, row in zip(train, fitted, strict=True)}
    extra = {}
    rows = {}
    for v, test in zip(views, held, strict=True):
        z, p = mesh.render(v.name, len(v.mask))
        ok = test & np.isfinite(z)
        if ok.sum() < 50:
            return dict(separate=False, reason="insufficient overlap")

        def error(table):
            fitted = np.maximum(*[p[ok] @ g[:3] + g[3] for g in table[v.name]])
            return float(np.mean(np.minimum(40, abs(fitted - v.rgb[ok].mean(1)))))

        rows[v.name] = [error(shared), error(single)]
        if direction is not None:
            extra[v.name] = error(common)
    a, b = np.mean(list(rows.values()), axis=0)
    c = float(np.mean(list(extra.values()))) if extra else None
    axis = direction.tolist() if c is not None and b - c > max(0.4, 0.05 * b) else None
    return dict(
        world_axis=axis,
        world_errors=extra,
        separate=bool(a - (c if axis else b) > max(1.2, 0.12 * a)),
        errors=rows,
        shared=float(a),
        per_view=float(b),
    )
