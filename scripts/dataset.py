"""Pack and run the frozen regression set without changing local benchmark output."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/datasets/regression-v1.sha256"
DEFAULT = ROOT / ".runtime/regression/regression-v1.zip"


def manifest(path=MANIFEST):
    files = {}
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if (
            not name.startswith(("results/", "audit/"))
            or ".." in Path(name).parts
            or name in files
        ):
            raise ValueError(f"Invalid dataset path: {name}")
        files[name] = digest
    if not files:
        raise ValueError("Empty dataset manifest")
    return files


def transfer(src, digest, name, dst=None):
    check = hashlib.sha256()
    for block in iter(lambda: src.read(1024 * 1024), b""):
        check.update(block)
        if dst is not None:
            dst.write(block)
    if check.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {name}")


def pack(root, archive, files):
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        pending = Path(tmp) / "data.zip"
        with zipfile.ZipFile(
            pending, "w", zipfile.ZIP_DEFLATED, compresslevel=3
        ) as out:
            for name, digest in files.items():
                # The frozen v1 ZIP retains the original results/ names.
                source = (
                    root / "output/benchmarks" / name.removeprefix("results/")
                    if name.startswith("results/")
                    else root / name
                )
                with source.open("rb") as src, out.open(name, "w") as dst:
                    transfer(src, digest, name, dst)
        pending.replace(archive)


def unpack(archive, files, target=None):
    with zipfile.ZipFile(archive) as data:
        if sorted(data.namelist()) != sorted(files):
            raise ValueError("Archive entries differ from the regression manifest")
        for name, digest in files.items():
            with data.open(name) as src:
                if target is None:
                    transfer(src, digest, name)
                else:
                    path = target / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as dst:
                        transfer(src, digest, name, dst)


def run(archive, files):
    # Historical tests resolve fixtures relative to __file__. Mirror only the
    # test harness and verified inputs, keeping the installed package under test.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        unpack(archive, files, work)
        (work / "output").mkdir()
        (work / "results").rename(work / "output/benchmarks")
        for folder in ("tests", "benchmarks", "scripts"):
            shutil.copytree(
                ROOT / folder,
                work / folder,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        for name in ("pyproject.toml", "generate"):
            shutil.copyfile(ROOT / name, work / name)
        env = dict(os.environ, VIEWSCULPT_BENCH="1", OPENBLAS_NUM_THREADS="1")
        report = work / "regression.xml"
        status = subprocess.call(
            [sys.executable, "-m", "pytest", "-q", f"--junitxml={report}"],
            cwd=work,
            env=env,
        )
        if status:
            return status
        if ET.parse(report).find(".//skipped") is not None:
            raise ValueError(
                "Incomplete regression run. Install the surface,dev,bench extras and check skipped tests."
            )
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "verify", "run"])
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    args = parser.parse_args()
    files = manifest()
    if args.action == "pack":
        pack(ROOT, args.archive, files)
    elif args.action == "verify":
        unpack(args.archive, files)
    else:
        return run(args.archive, files)
    print(f"{args.archive} ({len(files)} files, SHA-256 checked)")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        sys.exit(f"Dataset error: {error}")
