"""Prepare a local research workspace without replacing existing data."""

import os
from pathlib import Path


def setup(root):
    data = root / ".runtime"
    output = root / "output"
    for name in ("audit", "models", "regression", "providers"):
        (data / name).mkdir(parents=True, exist_ok=True)
    for name in ("2mv", "sculta", "img2threejs", "benchmarks"):
        (output / name).mkdir(parents=True, exist_ok=True)

    link = root / "audit"
    target = data / "audit"
    if not (link.is_symlink() and link.resolve() == target.resolve()):
        if link.exists() or link.is_symlink():
            raise FileExistsError(
                f"Existing path preserved: {link}. Expected link to {target}."
            )
        link.symlink_to(os.path.relpath(target, root), target_is_directory=True)
    print(f"Research data: {data}")
    print(f"Outputs: {output}")


if __name__ == "__main__":
    setup(Path(__file__).resolve().parents[1])
