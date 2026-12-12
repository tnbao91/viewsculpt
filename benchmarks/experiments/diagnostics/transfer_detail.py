"""Exercise feature detectors without telling them which character they receive."""

import json

from body_build import build as body
from curve_refine import run as lines
from part_refine import run as parts
from transfer_build import dest, inputs, tags


def enhance(path, images, folder, adaptive=False):
    folder.mkdir(exist_ok=False)
    params = None
    for key in ["parts", "lines", "body"]:
        target = folder / key
        try:
            if key == "parts":
                result = parts(path, images, target, adaptive=adaptive)
                params = target / "parts.json"
                print(key, len(result["parts"]), len(result["secondary"]), flush=True)
            elif key == "lines":
                result = lines(path, images, target, params)
                print(key, len(result["proposed"]), len(result["accepted"]), flush=True)
            else:
                body(path, images, target)
                print(
                    key,
                    json.loads((target / "report.json").read_text())["status"],
                    flush=True,
                )
            for name in ("reduced", "full", "body"):
                proposal = target / (name + ".glb")
                if proposal.exists():
                    path = proposal
                    break
        except ValueError as e:
            print(key, "failed", str(e)[:450], flush=True)
            (folder / (key + ".error")).write_text(str(e))
    return path


if __name__ == "__main__":
    for tag in tags:
        print(tag, flush=True)
        folder = dest / tag
        source = folder / "edge-clean.glb"
        if not source.exists():
            source = folder / "edge.glb"
        path = enhance(source, inputs(tag), folder / "detail")
        (folder / "enhanced.glb").write_bytes(path.read_bytes())
