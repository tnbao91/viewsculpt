"""Build a trusted agent script in a clean Blender process and render review views."""

import math
import runpy
import sys
from pathlib import Path

import bpy
from mathutils import Vector

CAMERAS = {
    "front": (0, -1, 0),
    "left": (-1, 0, 0),
    "back": (0, 1, 0),
    "right": (1, 0, 0),
    "top": (0, 0, 1),
    "bottom": (0, 0, -1),
    "oblique": (1, -2, 1.4),
}


def configure_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use = device.type == "METAL"
    if not any(device.use for device in prefs.devices):
        raise RuntimeError("Review requires a Metal GPU")
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = 384
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"


def main(images, script, destination):
    if not bpy.app.background:
        raise RuntimeError("Run review in a separate background Blender process")
    refs = {
        k: images / f"{k}.png"
        for k in CAMERAS
        if k != "oblique" and (images / f"{k}.png").is_file()
    }
    if not refs:
        raise ValueError("No named PNG references")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build = runpy.run_path(str(script))["build"]
    build(refs)
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    visible = runpy.run_path(str(Path(__file__).with_name("visibility.py")))[
        "visible_objects"
    ]()
    configure_gpu(scene)
    destination.mkdir(parents=True, exist_ok=False)
    if bpy.ops.wm.save_as_mainfile(filepath=str(destination / "scene.blend")) != {
        "FINISHED"
    }:
        raise RuntimeError("Unable to save scene")

    # Review lighting and camera are temporary and never written to the asset.
    for obj in scene.objects:
        if obj not in visible:
            obj.hide_render = True
    scene.world = bpy.data.worlds.new("Studio")
    # Uniform fill keeps the rear and side checks readable behind the key light.
    if not scene.world.node_tree:
        scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.45, 0.45, 0.45, 1)
    bpy.ops.object.light_add(type="AREA", location=(-2, -3, 4))
    light = bpy.context.object
    light.data.energy = 450
    light.data.shape = "DISK"
    light.data.size = 4
    light.rotation_euler = (-light.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.camera_add()
    camera = scene.camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2
    for name in CAMERAS:
        if name == "bottom" and name not in refs:
            continue
        camera.location = Vector(CAMERAS[name]).normalized() * 4
        camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
        if name in ("top", "bottom"):
            camera.rotation_euler = (0 if name == "top" else math.pi, 0, 0)
        scene.render.filepath = str(destination / f"{name}.png")
        if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
            raise RuntimeError(f"Render failed for {name}")
    write_sheet = runpy.run_path(str(Path(__file__).with_name("compare.py")))[
        "write_sheet"
    ]
    write_sheet(refs, destination)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[sys.argv.index("--") + 1 :]))
