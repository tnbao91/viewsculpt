import json
import subprocess
from pathlib import Path

import trimesh

root = Path("audit/material71")
for name in ["SheenChair", "FlightHelmet", "SciFiHelmet"]:
    p = root / name
    p.mkdir(exist_ok=True)

    def fetch(src, dst):
        if not dst.exists():
            subprocess.run(
                [
                    "curl",
                    "-LfsS",
                    "--retry",
                    "2",
                    "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/"
                    + name
                    + "/"
                    + src,
                    "-o",
                    str(dst),
                ],
                check=True,
            )

    fetch("README.md", root / (name + ".md"))
    f = p / (name + ".gltf")
    fetch("glTF/" + f.name, f)
    doc = json.loads(f.read_text())
    for item in doc["buffers"] + doc["images"]:
        target = p / item["uri"]
        assert target.resolve().parent == p.resolve()
        fetch("glTF/" + target.name, target)
    parts = trimesh.load(f, process=False).dump()
    print(
        name,
        [
            (
                len(m.faces),
                m.visual.uv.min(),
                m.visual.uv.max(),
                m.visual.material.baseColorTexture is not None,
            )
            for m in parts
        ],
        flush=True,
    )
