"""Canonical, independently shifted and malformed orthographic input sets."""

import numpy as np
from arch_fixture import model, pics
from freeform import reference
from hermite_cases import fixture, out
from pigment_cases import images

from viewsculpt import prepare

root = out.parent / "register"
tags = (
    "pig",
    "flat",
    "lean",
    "round",
    "tortoise",
    "beam",
    "spot",
    "beast",
    "stanford-bunny",
)


def truth(tag):
    if tag in tags[:3]:
        return fixture(tag)
    if tag in tags[3:6]:
        return model(tag)
    return reference(tag)


def inputs(tag):
    ref = truth(tag)
    return images(ref, "spot") if tag == "spot" else pics(ref)


def offset(im, dy, dx):
    # Transparent padding, never wrap content from the far side.
    a = np.asarray(im)
    result = np.zeros_like(a)
    y, x = np.where(np.ones(a.shape[:2], bool))
    valid = (y + dy >= 0) & (y + dy < len(a)) & (x + dx >= 0) & (x + dx < a.shape[1])
    y, x = y[valid], x[valid]
    result[y + dy, x + dx] = a[y, x]
    return result


def shifted(data, changes):
    return {k: offset(a, *changes[k]) if k in changes else a for k, a in data.items()}


if __name__ == "__main__":
    for tag in tags:
        data = inputs(tag)
        np.savez_compressed(root / f"{tag}.npz", **data)
        vs = prepare(data, 192, aligned=True)
        print(
            tag,
            [
                (
                    v.name,
                    *[
                        tuple(int(x) for x in (i.min(), i.max()))
                        for i in np.where(v.mask)
                    ],
                )
                for v in vs
            ],
            flush=True,
        )
