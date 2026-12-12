"""Bundle only validated meshes together with observations and input PNGs."""

import re
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

from relief_review import cases, dest, folder, names


def pack():
    hashes = {}
    for i in (1, 2, 3):
        for row in (dest / f"check{i}.log").read_text().splitlines():
            if row.startswith("MATCH "):
                _, key, h = row.split()
                hashes[key] = h
    assert set(hashes) == set(cases)
    (dest / "hashes.txt").write_text("".join(f"{hashes[k]}  {k}\n" for k in cases))
    path = dest / "viewsculpt-relief.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for name in [
            "README.md",
            "hashes.txt",
            "tests-final.log",
            "review-final.log",
            "global.csv",
            "face.csv",
            "comparison.png",
            "ablate.png",
            "world-versions.png",
            "probe.log",
        ]:
            z.write(dest / name, name)
        for spec in cases:
            src, old = folder(*spec.split("/"))
            d = dest / "final" / spec
            for k in names:
                z.write(src / (k + ".png"), f"inputs/{spec}/{k}.png")
            for f in d.iterdir():
                if f.suffix in {".png", ".json", ".glb"}:
                    z.write(f, f.relative_to(dest))
            z.write(
                old / "candidate.glb",
                f"final/{spec}/before.glb"
                if (d / "relief.glb").exists()
                else f"final/{spec}/retained.glb",
            )
    with ZipFile(path) as z:
        assert z.testzip() is None
        for s in re.findall(r"\]\(([^)]+)\)", (dest / "README.md").read_text()):
            assert s in z.namelist(), s
        for spec in cases:
            candidate = f"final/{spec}/relief.glb"
            if candidate not in z.namelist():
                candidate = f"final/{spec}/retained.glb"
            assert sha256(z.read(candidate)).hexdigest() == hashes[spec]
        print(
            path.stat().st_size,
            len(z.namelist()),
            sum(k.endswith(".glb") for k in z.namelist()),
        )


if __name__ == "__main__":
    pack()
