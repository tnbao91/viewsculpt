"""Prepare a local research workspace without replacing existing data."""

import os
from pathlib import Path


def setup(root):
    data = root.parent / "viewsculpt-data"
    output = root / "output"
    for name in ("audit", "models", "regression", "archive"):
        (data / name).mkdir(parents=True, exist_ok=True)
    for name in ("results", "reports", "exports"):
        (output / name).mkdir(parents=True, exist_ok=True)

    links = {
        root / "audit": data / "audit",
        root / "results": output / "results",
        output / "results/viewer.html": output / "exports/viewer.html",
    }
    for name in ("report.md", "measurements.csv", "comparison.png", "sections.png"):
        links[output / "results" / name] = output / "reports" / name
    for link, target in links.items():
        if link.is_symlink() and link.resolve() == target.resolve():
            continue
        if link.exists() or link.is_symlink():
            raise FileExistsError(
                f"Existing path preserved: {link}. Expected link to {target}."
            )
        link.symlink_to(
            os.path.relpath(target, link.parent), target_is_directory=target.is_dir()
        )
    print(f"Research data: {data}")
    print(f"Outputs: {output}")


if __name__ == "__main__":
    setup(Path(__file__).resolve().parents[1])
