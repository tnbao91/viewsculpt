"""Run the adaptive lighting experiment with the same five PNGs."""

import sys
import traceback

from clay_five import run
from lamp_data import root

if __name__ == "__main__":
    mode = sys.argv[1]
    failed = []
    for tag in sys.argv[2:]:
        folder = root / mode / tag
        print(folder, flush=True)
        try:
            run(folder, folder / "auto", feet=True, auto_light=True)
        except Exception:
            failed.append(tag)
            traceback.print_exc()
    if failed:
        raise SystemExit(f"Failed builds: {failed}")
