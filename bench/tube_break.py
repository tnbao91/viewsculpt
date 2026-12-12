"""Exploratory cut of periodic surfaces. Does not enter production selection."""

import numpy as np
from tube_cases import Mesh, dest, plot, review, samples, verify
from tube_holdout import inputs, shape

from viewsculpt import prepare
from viewsculpt.clay import measure
from viewsculpt.clay_math import fragments
from viewsculpt.sweep import illumination


def locate(obj, vs):
    data, _, (lit, dark) = illumination(obj, vs)
    hits = np.zeros(256)
    for v, (_, img, mask) in zip(vs, data, strict=True):
        ids, _, _ = fragments(obj.vertices @ v.R.T * 96, obj.faces, 192)
        z, p = obj.render(v.name, 192)
        valid = mask & (ids >= 0)
        err = abs(img - np.maximum(p @ lit[:3] + lit[3], p @ dark[:3] + dark[3]))
        i = obj.faces[ids[valid], 0] // 64
        hits += np.bincount(i, weights=np.maximum(0, err[valid] - 20), minlength=256)
    i = np.argmax(hits + np.roll(hits, 1) + np.roll(hits, -1))
    return i


def cut(obj, c, g):
    coords = obj.vertices.reshape(256, 64, 3)
    span = np.linspace(c + g / 2, c + 256 - g / 2, 256)
    low = np.floor(span).astype(int)
    w = (span - low)[:, None, None]
    rings = coords[low % 256] * (1 - w) + coords[(low + 1) % 256] * w
    ends = rings[[0, -1]]
    centers = ends.mean(1, keepdims=True)
    rim = centers + 0.99 * (ends - centers)
    v = np.concatenate([rings.reshape(-1, 3), rim.reshape(-1, 3), centers[:, 0]])
    i = np.arange(255 * 64).reshape(255, 64)
    j = np.roll(i, -1, 1)
    f = np.stack([i, j, i + 64, i + 64, j, j + 64], 2).reshape(-1, 3)
    for end in [0, 1]:
        a = np.arange(64) + end * 255 * 64
        b = np.roll(a, -1)
        d = np.arange(64) + (256 + end) * 64
        e = np.roll(d, -1)
        center = np.full_like(a, len(v) - 2 + end)
        cap = np.stack([b, a, d, b, d, e, e, d, center], 1).reshape(-1, 3)
        f = np.vstack([f, cap[:, ::-1] if end else cap])
    return Mesh(v, f)


def fit(obj, vs):
    c = locate(obj, vs)
    best = measure(obj, vs)
    print("initial", c, best, flush=True)
    chosen = None
    for dc in np.arange(-3, 3.01, 0.5):
        for width in [1.0, 2.0, 3.0, 4.0]:
            m = cut(obj, c + dc, width)
            loss = measure(m, vs)
            if loss < best:
                best = loss
                chosen = c + dc, width
    if chosen is None:
        raise ValueError("No supported break")
    c, g = chosen
    for dc in np.arange(-0.35, 0.36, 0.1):
        for width in np.arange(g - 0.5, g + 0.51, 0.25):
            m = cut(obj, c + dc, width)
            loss = measure(m, vs)
            if loss < best:
                best = loss
                chosen = c + dc, width
    print("fit", chosen, best, flush=True)
    return cut(obj, *chosen)


if __name__ == "__main__":
    truth = shape("slit")
    vs = prepare(inputs(truth), 192, aligned=True)
    obj = Mesh.load(dest.parent / "before-guard/probe-slit.glb")
    m = fit(obj, vs)
    path = dest.parent / "experimental-slit.glb"
    m.save(path)
    out = Mesh.load(path)
    print(verify(out, 2), review(out, dict(samples(truth))), flush=True)
    plot(
        "tubes/break.png",
        {
            "Reference": truth,
            "Clay": Mesh.load(dest / "clay-slit.glb"),
            "Experimental": out,
        },
        ["front", "left", "top", 37, -45],
        True,
    )
