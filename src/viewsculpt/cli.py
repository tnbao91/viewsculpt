"""Read-only final asset evaluation."""

import argparse
import json
import subprocess
from pathlib import Path

from .evaluation.observer import evaluate
from .views import ROT


def main(argv=None):
    p = argparse.ArgumentParser(prog="viewsculpt")
    sub = p.add_subparsers(dest="action", required=True)
    ev = sub.add_parser(
        "evaluate",
        help="Measure one finished GLB",
        allow_abbrev=False,
    )
    ev.add_argument("file", type=Path, metavar="GLB")
    ev.add_argument(
        "--images",
        type=Path,
        help="Directory of calibrated front/left/back/right/top/bottom PNGs",
    )
    ev.add_argument(
        "--reference",
        type=Path,
        help="Optional reference GLB in the same coordinate frame",
    )
    ev.add_argument("--angles", nargs="+", default=["37"])
    ev.add_argument("--size", type=int, default=192)
    ev.add_argument(
        "-o", "--output", type=Path, help="New JSON report. Default is stdout."
    )
    check = sub.add_parser("compare", help="Compare two GLBs on Metal")
    check.add_argument("reference")
    check.add_argument("candidate")
    check.add_argument("--size", type=int, default=256)
    check.add_argument("--angles", nargs="+", default=["front", "left", "back", "37"])
    a = p.parse_args(argv)
    try:
        if a.action == "compare":
            report = evaluate(
                a.candidate,
                reference=a.reference,
                angles=a.angles,
                size=a.size,
            )["reference"]
        else:
            if a.output and (a.output.suffix.lower() != ".json" or a.output.exists()):
                p.error("Choose a new .json report path")
            images = {}
            if a.images:
                images = {
                    k: a.images / f"{k}.png"
                    for k in ROT
                    if (a.images / f"{k}.png").is_file()
                }
                if not images:
                    p.error("No named reference PNGs found")
            report = evaluate(
                a.file,
                images=images,
                reference=a.reference,
                angles=a.angles,
                size=a.size,
            )
        data = json.dumps(report, indent=2, allow_nan=False)
        if a.action == "evaluate" and a.output:
            a.output.parent.mkdir(exist_ok=True, parents=True)
            with a.output.open("x") as stream:
                stream.write(data + "\n")
        else:
            print(data)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))
