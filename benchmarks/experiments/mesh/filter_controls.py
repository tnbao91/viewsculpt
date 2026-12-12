import json

from filter_build import process
from lamp import policy
from relief_probe import dest, inputs, root

if __name__ == "__main__":
    controls = root.parent / "filter" / "controls"
    controls.mkdir(exist_ok=True)
    for tag in ["otter", "hare", "cub", "robot", "rook"]:
        folder = root / "drift" / tag / "auto"
        _, views, _ = inputs(tag, "drift", "candidate")
        lighting = json.loads((folder / "run.json").read_text())["lighting"]
        path = dest / "final/drift" / tag / "relief.glb"
        if not path.exists():
            path = folder / "candidate.glb"
        print(tag, path, flush=True)
        with policy(lighting["separate"], lighting.get("world_axis")):
            process(
                path,
                views,
                folder,
                controls / tag,
                json.loads((folder / "run.json").read_text())["source_euler"],
            )
