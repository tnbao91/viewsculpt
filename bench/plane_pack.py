"""Package the selected outputs and check each archived byte."""

import hashlib
import re
import zipfile

import trimesh
from body_build import verify
from plane_review import dest, names, paths, target

from viewsculpt import Mesh


def pack():
    files = {
        k: dest / k
        for k in [
            "README.md",
            "comparison.png",
            "sections.png",
            "tests.log",
            "scores.csv",
            "review.log",
        ]
    }
    for tag in [
        "robot",
        "radio",
        "console",
        "panel",
        "seal",
        "raised",
        "shallow",
        "deep",
    ]:
        a, b = paths(tag)
        gt = target(tag)
        euler = trimesh.Trimesh(gt.vertices, gt.faces, process=False).euler_number
        for key, path in [("prior", a), ("final", b)]:
            verify(Mesh.load(path), euler)
            files[f"{tag}/{key}.glb"] = path
        files[tag + "-masks.png"] = dest / (tag + "-masks.png")
        if tag in ["seal", "panel"]:
            files[tag + "/decision.json"] = b.parent / "decision.json"
            continue
        folder = dest / tag
        if tag == "robot":
            folder = dest.parent / "lamp/drift/robot"
        for name in names:
            files[f"{tag}/inputs/{name}.png"] = folder / (name + ".png")
        build = (
            dest
            / tag
            / (
                {
                    "radio": "replay",
                    "console": "cpu",
                    "robot": "",
                    "raised": "base",
                }.get(tag, "combined")
            )
        )
        assert (build / "candidate.glb").read_bytes() == b.read_bytes()
        for item in [
            "run.json",
            "planes/decision.json",
            "cpu-fit/run.json",
            "cpu-fit/planes/decision.json",
        ]:
            if (build / item).exists():
                files[tag + "/" + item] = build / item
    assert all(
        name in files
        for name in re.findall(r"\]\(([^)]+)\)", files["README.md"].read_text())
    )
    output = dest / "viewsculpt-planes.zip"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for k, p in files.items():
            z.write(p, k)
        z.writestr(
            "SHA256SUMS",
            "".join(
                hashlib.sha256(p.read_bytes()).hexdigest() + "  " + k + "\n"
                for k, p in files.items()
            ),
        )
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None and all(
            z.read(k) == p.read_bytes() for k, p in files.items()
        )
    print(output, len(files), output.stat().st_size)


if __name__ == "__main__":
    pack()
