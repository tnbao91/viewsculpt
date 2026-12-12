"""Render matched lighting experiments. Never pass scene parameters to the estimator."""

import numpy as np
from PIL import Image
from under_eval import dest, names, truth

root = dest.parent / "lamp"


def generate(tag, mode):
    folder = root / mode / tag
    folder.mkdir(exist_ok=True, parents=True)
    m = truth(tag)
    for k, vec, gain in zip(
        names,
        [
            (0.45, 0.59, 0.67),
            (-0.6, 0.5, 0.62),
            (0.67, 0.35, 0.59),
            (-0.25, 0.8, 0.6),
            (-0.46, 0.4, 0.8),
        ],
        [1, 0.9, 1.07, 1.05, 0.95],
    ):
        z, p = m.render(k, 192)
        if mode == "gain":
            vec = (-0.51, 0.57, 0.64)
        if mode in {"world", "side"}:
            from viewsculpt.mesh import rotation

            vec = rotation(k) @ (
                [-0.55, 0.74, 0.39] if mode == "world" else [0.77, 0.49, -0.41]
            )
        grey = (88 + 114 * np.maximum(0, p @ vec) + 18 * p[:, :, 2]) * gain
        rgb = np.clip(grey[..., None] * [0.98, 1, 1.03], 0, 255)
        Image.fromarray(np.dstack([rgb, np.isfinite(z) * 255]).astype(np.uint8)).save(
            folder / (k + ".png")
        )


if __name__ == "__main__":
    import sys
    import traceback

    from clay_five import run

    mode = sys.argv[1]
    failed = []
    for tag in sys.argv[2:]:
        print(mode, tag, flush=True)
        generate(tag, mode)
        folder = root / mode / tag
        try:
            run(folder, folder / "prior", feet=True)
        except Exception:
            failed.append(tag)
            traceback.print_exc()
    if failed:
        raise SystemExit(f"Failed builds: {failed}")
