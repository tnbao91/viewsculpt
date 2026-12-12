"""Recreate missing regression targets only when all five archived views match."""

import runpy
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "keys51/bank",
    "caps52/loft",
    "fillet53/tray",
    "fillet53/shallow",
    "fillet53/bin",
    "rib54/pair",
    "rib54/flank",
    "rib54/blur-locker",
)
VIEWS = ("front", "left", "right", "back", "top")


def generate(work):
    # Historical generators derive the output tree from their own file paths.
    bench = work.parent / "benchmarks"
    shutil.copytree(
        ROOT / "benchmarks", bench, ignore=shutil.ignore_patterns("__pycache__")
    )
    sys.path.insert(0, str(bench))
    from launch import configure

    configure(bench)
    for case in CASES:
        (work / case).parent.mkdir(exist_ok=True)

    import fillet53_run
    import rib54_cases

    # Angle variants need unrelated archived assets. Keep the last four fresh
    # designs in their original order for fillet53_fresh.
    fillet53_run.extra = [t for t in fillet53_run.extra if not t.startswith("angle")]
    for module in ("keys51_cases", "caps52_cases", "fillet53_cases", "fillet53_fresh"):
        runpy.run_module(module, run_name="__main__")
    for case in CASES:
        if case.startswith("rib54/"):
            rib54_cases.generate(Path(case).name)


def main():
    missing = [
        case for case in CASES if not (ROOT / "audit" / case / "target.glb").exists()
    ]
    if not missing:
        print("All regression targets are present.")
        return
    images = [Path(case) / f"{face}.png" for case in missing for face in VIEWS]
    for image in images:
        if not (ROOT / "audit" / image).is_file():
            raise SystemExit(f"Missing archived image: audit/{image}")
    with TemporaryDirectory() as tmp:
        work = Path(tmp) / "audit"
        work.mkdir()
        generate(work)
        for image in images:
            with (
                Image.open(ROOT / "audit" / image) as old,
                Image.open(work / image) as new,
            ):
                if (
                    old.mode != new.mode
                    or old.size != new.size
                    or old.tobytes() != new.tobytes()
                ):
                    raise SystemExit(f"Pixel mismatch: {image}")
        for case in missing:
            path = Path(case) / "target.glb"
            with (ROOT / "audit" / path).open("xb") as output:
                output.write((work / path).read_bytes())
            print(f"Restored audit/{path}")


if __name__ == "__main__":
    main()
