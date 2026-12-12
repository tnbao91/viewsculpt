"""Pack only reopened outputs, their inputs and review evidence."""

import hashlib
import re
import zipfile

from body_build import verify
from warp_batch import cases, out, source
from warp_build import read

from viewsculpt import Mesh


def pack():
    root = out.parent
    files = {
        name: root / name
        for name in "README.md face.png section.png tall-section.png wide-section.png scores.csv regions.csv selected.log selected-regions.log checks.log rechecked.log sections.log tests.log".split()
    }
    for case in cases:
        base, _, _, prior = source(case)
        folder = root / "regular" / case
        path = folder / read(folder / "decision.json")["selected"]
        verify(Mesh.load(path), verify(Mesh.load(prior), None)["euler"])
        for item in ["masks.png", "decision.json"]:
            files[str((folder / item).relative_to(root))] = folder / item
        files[f"regular/{case}/prior.glb"] = prior
        files[f"regular/{case}/" + path.name] = path
        if case == "drift/otter":
            assert path.read_bytes() == (root / "selected/candidate.glb").read_bytes()
            files["selected/candidate.glb"] = path
            for k in ["front", "left", "back", "right", "top"]:
                files["selected/inputs/" + k + ".png"] = base / (k + ".png")
    for tag in ["mug", "tall", "wide"]:
        folder = root / ("new-mug" if tag == "mug" else "final-" + tag)
        prior = next(
            x
            for x in read(folder / "run.json")["options"]
            if x["accepted"] and not x["path"].startswith("cavity/")
        )
        for item in ["candidate.glb", "masks.png", "run.json", "cavity/decision.json"]:
            files[folder.name + "/" + item] = folder / item
        files[folder.name + "/prior.glb"] = folder / prior["path"]
        for k in ["front", "left", "back", "right", "top"]:
            files[folder.name + "/inputs/" + k + ".png"] = (
                root / "objects" / tag / (k + ".png")
            )
    assert all(
        link in files
        for link in re.findall(r"\]\(([^)]+)\)", files["README.md"].read_text())
    )
    dst = root / "viewsculpt-warp.zip"
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for name, path in files.items():
            z.write(path, name)
        z.writestr(
            "SHA256SUMS",
            "".join(
                hashlib.sha256(p.read_bytes()).hexdigest() + "  " + k + "\n"
                for k, p in files.items()
            ),
        )
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None and all(
            z.read(k) == p.read_bytes() for k, p in files.items()
        )
        print(len(files), dst.stat().st_size)


if __name__ == "__main__":
    pack()
