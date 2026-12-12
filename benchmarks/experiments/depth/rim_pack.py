"""Archive the reviewed GLBs, inputs and measurements."""

import shutil
import zipfile

from rim_review import out
from rim_trial import dest, names, root


def pack():
    shutil.copy(root / "tests.log", out)
    for tag in ["robot", "keys", "mixed", "switches", "radio", "console", "pad"]:
        folder = (
            dest / tag
            if tag in ("radio", "console", "pad")
            else dest.parent / "nested/release" / tag
        )
        for name in names:
            shutil.copy(folder / (name + ".png"), out / tag)
    assert (out / "robot/after.glb").read_bytes() == (
        root / "aligned-cli/candidate.glb"
    ).read_bytes()
    path = root / "viewsculpt-rim.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and all(
            z.read(k) == (out / k).read_bytes() for k in z.namelist()
        )
        print(len(z.namelist()), path.stat().st_size)


if __name__ == "__main__":
    pack()
