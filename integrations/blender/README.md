# Blender Agent

The agent working with you builds the scene with Blender’s Python API. The repository provides commands to build a draft, render it for review and export the chosen version. No Layer, API token or dedicated server is required. Run only trusted scripts, because Python in Blender can access files on your computer.

## Agent workflow

To build or edit a model from images, use [`$blender-image-to-3d`](../../.agents/skills/blender-image-to-3d/SKILL.md) (Option C). If the agent does not load the skill automatically, read that file directly. If you already have an approved scene, skip straight to the export command.

1. Open the PNG images named for their camera positions. Identify the axes, proportions, symmetric details and parts that are hard to see. If reference images conflict, record your assumptions. Use images with the same orthographic framing and never crop images individually.
2. Write the script in the asset’s working directory, for example `output/blender/chair/model.py`. Define `build(references)`, which receives a dictionary of view names and absolute PNG paths. The function creates meshes in an empty scene. Use Blender’s +Z up, with the front facing −Y and a frame from −1 to 1. Keep editable parts separate and assign suitable materials and UVs. Create only objects that belong to the asset.
3. Run the review command below with a new version directory. Open `review.html` to compare each PNG with the reference of the same name, and check `oblique.png` for depth errors. Edit the script and run again as needed. Never use the ViewSculpt score to drive the loop.
4. Once approved, pass that version’s `scene.blend` to `./generate blender`. You can also use a Blender file you edited and saved by hand or through Blender MCP. If you edit the scene manually, review it again in Blender before export.

## Run on a Mac

Run from the repository root. Tested with Blender 5.3.1 on Apple Silicon. Replace `work/images` with your image directory and `work/model.py` with the script that defines `build(references)` from step 2.

```sh
export BLENDER_BIN="${BLENDER_BIN:-/Applications/Blender.app/Contents/MacOS/Blender}"
"$BLENDER_BIN" -b --factory-startup --disable-autoexec --python-exit-code 1 \
  -P integrations/blender/review.py -- work/images \
  work/model.py output/blender/demo-v1
```

The review page pairs each reference image with the render from the same view. Blender always renders front, left, back, right, top and oblique views. The bottom view is added when `bottom.png` exists. Orthographic views without a reference image appear under the additional checks. Keep the reference image directory separate when running `./generate blender`.

The review uses Cycles on the Metal GPU with CPU devices disabled. It stops if Metal is unavailable. On the first run, Blender can take a few minutes to compile shaders. The orthographic cameras and preview lights are added after the scene is saved. The output must be a new directory. If rendering fails partway through, use only a version that has every image and has been reviewed.

```sh
./generate blender work/images output/blender/demo-v1/scene.blend output/blender/demo.glb
```

Export runs Blender in a separate process with auto-execution disabled. The source file is never overwritten. The output is a static GLB of the objects that are visible in the viewport and renderable in the active view layer, including the state of parent collections. Modifiers are applied, the axes are converted to Y-up, and cameras, lights and animation are excluded. Hide reference objects and check external textures before export. ViewSculpt reads the GLB and the reference images, then writes `demo.viewsculpt.json`.

`BLENDER_BIN` sets the path to the executable. If it is unset, the export command looks for `blender` on `PATH` and then tries the default macOS location.
