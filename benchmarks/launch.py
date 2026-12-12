"""Run a benchmark by its unique script name without importing other experiments."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def folders_for(root):
    # The historical experiments import each other by bare module name.
    folders = [root / name for name in ("core", "generators", "evaluation")]
    folders.extend(
        sorted(
            p
            for p in (root / "experiments").iterdir()
            if p.is_dir() and not p.name.startswith("_")
        )
    )
    return folders


def configure(root=ROOT, *, research=True):
    if research:
        from legacy._compat import register

        register()
    folders = folders_for(root)
    sys.path[:0] = [str(p) for p in folders if str(p) not in sys.path]
    return folders


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python benchmarks/launch.py NAME [args ...]")
    name = sys.argv.pop(1).removesuffix(".py")
    if not name.isidentifier():
        raise SystemExit(f"Invalid benchmark name: {name}")
    matches = [
        folder / f"{name}.py"
        for folder in configure(research=name != "run")
        if (folder / f"{name}.py").is_file()
    ]
    if len(matches) != 1:
        raise SystemExit(f"Expected one benchmark named {name}, found {len(matches)}")
    runpy.run_path(str(matches[0]), run_name="__main__")


if __name__ == "__main__":
    main()
