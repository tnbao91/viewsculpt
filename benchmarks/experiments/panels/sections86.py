import runpy
from pathlib import Path

import parallax85

release = Path("audit/sections86/release")
parallax85.release = release
if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).with_name("parallax85_external.py")), run_name="__main__"
    )
