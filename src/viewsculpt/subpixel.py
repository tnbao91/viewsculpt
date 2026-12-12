"""Recover the pixel lattice after a bilinear shift of opaque cutouts."""

import numpy as np


def _phase(a, axis):
    prev = np.roll(a, 1, axis)
    nxt = np.roll(a, -1, axis)
    soft = (a > 0) & (a < 255)
    votes = np.r_[
        255 - a[soft & (prev == 0) & (nxt == 255)], a[soft & (prev == 255) & (nxt == 0)]
    ]
    if not votes.size:
        return 0.0
    hist = np.bincount(votes, minlength=256)
    i = int(np.argmax(hist[:-1] + hist[1:]))
    close = votes[(votes >= i) & (votes <= i + 1)]
    if len(close) < max(4, 0.3 * len(votes)):
        return 0.0
    f = (i + 0.5) / 255
    return f if f <= 0.5 else f - 1


def _filter(x, phase, reverse=False):
    for axis, t in enumerate(phase):
        if t:
            direction = (1 if t > 0 else -1) * (-1 if reverse else 1)
            x = x + abs(t) * (np.roll(x, direction, axis) - x)
    return x


def recover(rgba):
    a = rgba[..., 3]
    if not ((a > 0) & (a < 255)).any() or a[[0, -1]].any() or a[:, [0, -1]].any():
        return
    if np.count_nonzero((a > 0) & (a < 255)) > a.size // 3:
        return
    phase = [_phase(a, i) for i in (0, 1)]
    if not any(phase):
        return
    alpha = a.astype("f") / 255
    # Only mixed-alpha pixels need a decision. Traverse in causal order so
    # the other three taps of the bilinear kernel are already known.
    mask = (a == 255).astype("f")
    sy, sx = [1 if t >= 0 else -1 for t in phase]
    y, x = np.where(((a > 0) & (a < 255))[::sy, ::sx])
    m = mask[::sy, ::sx]
    obs = alpha[::sy, ::sx][y, x]
    u, v = map(abs, phase)
    for i, j, val in zip(y.tolist(), x.tolist(), obs.tolist(), strict=True):
        prev = (
            u * (1 - v) * m[i - 1, j]
            + v * (1 - u) * m[i, j - 1]
            + u * v * m[i - 1, j - 1]
        )
        m[i, j] = val - prev > 0.5 * (1 - u) * (1 - v)
    if np.max(abs(_filter(mask, phase) - alpha)) > 3 / 255:
        return
    rgb = rgba[..., :3].astype("f") * alpha[..., None]
    # Bounded least squares on premultiplied color with known foreground.
    fit = _filter(rgb, phase, True) / np.maximum(
        _filter(alpha, phase, True)[..., None], 1e-6
    )
    fit *= mask[..., None]
    for _ in range(6):
        fit += _filter(rgb - _filter(fit, phase), phase, True) * mask[..., None]
        np.clip(fit, 0, 255, out=fit)
    return np.rint(fit).astype("uint8"), mask.astype(bool), phase


def prepare_registered(images, size, masks=None):
    """Recover bilinearly shifted alpha cutouts, then register orthographic views.
    Explicit masks, RGB, and unrelated alpha patterns keep integer alignment.
    Input must be a mapping from camera names to unprocessed images.
    """
    from .images import _rgba, prepare
    from .registration import register_views

    if not isinstance(images, dict):
        raise ValueError("Subpixel alignment needs original images keyed by camera")
    masked = (
        set(masks) if isinstance(masks, dict) else set() if masks is None else {"front"}
    )
    fixed = {}
    corrections = {}
    for k, image in images.items():
        a = _rgba(image)
        if a.shape[0] != a.shape[1]:
            raise ValueError("Aligned views must be square")
        fixed[k] = a
        if k in masked:
            continue
        result = recover(a)
        if result is None:
            continue
        rgb, m, phase = result
        fixed[k] = np.dstack([rgb, m.astype("uint8") * 255])
        corrections[k] = [-float(f) * size / len(a) for f in phase]
    moved, info = register_views(prepare(fixed, size, masks, aligned=True))
    total = {
        k: [x + y for x, y in zip(shifts, corrections.get(k, [0, 0]), strict=True)]
        for k, shifts in info["shifts_yx"].items()
    }
    if any(abs(t) > size // 8 for pair in total.values() for t in pair):
        raise ValueError("Excessive subpixel translation")
    info.update(
        applied=bool(corrections) or info["applied"],
        fixed_views=sorted(k for k, p in total.items() if not any(p)),
        subpixel_yx=corrections,
        total_shifts_yx=total,
    )
    return moved, info
