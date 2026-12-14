"""Run actual authoring tools in temporary workspaces on a configured Mac."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.exporters


@pytest.mark.parametrize("provider", ["sculta", "img2threejs", "blender"])
def test_export_and_evaluate(provider, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    image = Image.new("RGBA", (64, 64))
    image.paste((160, 160, 160, 255), (16, 16, 48, 48))
    image.save(images / "front.png")
    if provider == "sculta":
        source = tmp_path / "box.sculta"
        source.write_text("shape = box(1,1,1)\n")
        args = [source]
    elif provider == "img2threejs":
        source = tmp_path / "box.ts"
        source.write_text("""import { Mesh, BoxGeometry, MeshStandardMaterial } from 'three'
export function box() { return new Mesh(new BoxGeometry(), new MeshStandardMaterial()) }
""")
        args = [source, "box"]
    else:
        blender = (
            os.getenv("BLENDER_BIN")
            or shutil.which("blender")
            or "/Applications/Blender.app/Contents/MacOS/Blender"
        )
        script = tmp_path / "build.py"
        script.write_text("""import bpy
def build(references):
    bpy.ops.mesh.primitive_cube_add(size=1)
    for flag in ("hide_render", "hide_viewport"):
        bpy.ops.mesh.primitive_cube_add(size=1.6)
        setattr(bpy.context.object, flag, True)
    bpy.ops.mesh.primitive_cube_add(size=1.8)
    bpy.context.object.hide_set(True)
    hidden = bpy.data.collections.new("hidden")
    bpy.context.scene.collection.children.link(hidden)
    hidden.hide_render = True
    bpy.ops.mesh.primitive_cube_add(size=1.4)
    obj = bpy.context.object
    hidden.objects.link(obj)
    bpy.context.scene.collection.objects.unlink(obj)
""")
        review = tmp_path / "review"
        subprocess.run(
            [
                blender,
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "-P",
                ROOT / "integrations/blender/review.py",
                "--",
                images,
                script,
                review,
            ],
            check=True,
        )
        with Image.open(review / "front.png") as preview:
            left, top, right, bottom = preview.getchannel("A").getbbox()
            assert abs((right - left) / preview.width - 0.5) < 0.02
            assert abs((bottom - top) / preview.height - 0.5) < 0.02
        sheet = (review / "review.html").read_text()
        assert sheet.count('alt="Reference ') == 1
        for view in ("front", "left", "back", "right", "top"):
            assert sheet.count(f'alt="Blender {view}"') == 1
            with Image.open(review / f"{view}.png") as preview:
                assert preview.getchannel("A").getbbox()
        assert (review / "oblique.png").is_file()
        source = review / "scene.blend"
        args = [source]
    before = source.read_bytes()
    output = tmp_path / "new" / "model.glb"
    subprocess.run([ROOT / "generate", provider, images, *args, output], check=True)
    assert source.read_bytes() == before
    report = json.loads(output.with_suffix(".viewsculpt.json").read_text())
    assert report["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert report["renderer"] == "Metal"
    assert report["triangles"] == 12
    assert set(report["images"]) == {"front"}
    assert report["images"]["front"]["iou"] == 1
