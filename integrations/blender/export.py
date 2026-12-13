"""Export the active scene of a reviewed file from an isolated Blender process."""

import os
import runpy
import sys
import tempfile
from pathlib import Path

import bpy


def main(source, output):
    if not bpy.app.background:
        raise RuntimeError("Use ./generate blender from a terminal")
    if os.path.lexists(output):
        raise FileExistsError(output)
    if bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False) != {"FINISHED"}:
        raise RuntimeError("Could not load Blender scene")
    visible = runpy.run_path(str(Path(__file__).with_name("visibility.py")))[
        "visible_objects"
    ]()
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj in visible)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "scene.glb"
        status = bpy.ops.export_scene.gltf(
            filepath=str(path),
            export_format="GLB",
            use_active_scene=True,
            use_visible=True,
            use_selection=True,
            export_yup=True,
            export_apply=True,
            export_animations=False,
            export_cameras=False,
            export_lights=False,
        )
        if status != {"FINISHED"} or not path.is_file() or path.stat().st_size < 20:
            raise RuntimeError("Blender did not export a valid GLB")
        os.link(path, output)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[sys.argv.index("--") + 1 :]))
