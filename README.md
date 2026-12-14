# ViewSculpt

Choose **one** modeling tool per run. After it exports a GLB, `./generate` starts ViewSculpt in a separate process and saves a report beside the model. The evaluator reads only the finished GLB and the supplied references. A low score never triggers mesh edits or a retry with another tool.

## Install on Apple Silicon Macs

Use Python 3.12 and uv. Image comparisons require Swift and Metal. If you only need to evaluate existing GLBs, skip the last two commands.

```sh
uv venv --python 3.12
source env.sh
uv pip install -e .
viewsculpt install
viewsculpt status --json
```

Installing the modeling tools requires Node.js 24, npm, curl and tar. Install Blender separately and set `BLENDER_BIN` if needed. The Three.js exporter uses Google Chrome.

## Manage the modeling tools

The ViewSculpt wheel includes the evaluator, installation manager, integrations, Blender skill and [release manifest](src/viewsculpt/release/manifest.json). Each release has a unique version. Two lockfiles beside the manifest pin npm package versions and checksums. ViewSculpt downloads the remaining packages and skills during installation. Status checks work offline.

| Command | Behavior |
| --- | --- |
| `viewsculpt install` | Set up the tools for the first time. Leave an existing installation intact. |
| `viewsculpt status --json` | Show the installed version, the running wheel’s version and each component’s status. |
| `viewsculpt update` | Install a newer version from the running wheel or initialize a missing installation. |
| `viewsculpt repair` | Rebuild the tools from the running wheel, even at the same version. |
| `viewsculpt uninstall` | Remove the managed tools. Keep Blender, the Python environment, project data and manual installations. |

The default location is `~/.local/share/viewsculpt`. Set `VIEWSCULPT_HOME` or pass `--home PATH` after the subcommand. Set `VIEWSCULPT_HOME` to the same location when running `./generate`. A manual provider directory set via `VIEWSCULPT_PROVIDERS_DIR` takes precedence during export. Without a managed installation, the repository also supports the legacy `.runtime/providers` directory.

### Upgrade a standalone installation

Install a newer, verified wheel with `uv pip install --upgrade /path/to/viewsculpt-X.Y.Z-py3-none-any.whl`, then run `viewsculpt update`. The CLI reads the available version from the supplied wheel and never checks online for releases. If a download, verification or smoke test fails before activation, the `current` link still points to the previous tools. Your Python package manager handles the wheel upgrade separately.

### Integrate with a host application

Verify the wheel against a SHA-256 digest from a trusted source, then extract it into a private temporary directory. Run `python -I -S /path/to/viewsculpt/manager.py status --home PATH --json`. Replace `status` with any operation in the table and use the same home directory throughout.

JSON schema version 1 includes `ok`, `installed`, `ready`, `version`, `availableVersion`, `updateAvailable` and `components`. Failed operations return a nonzero exit code, `ok=false` and an `error` field. A successful installation can report `ready=false` if Blender is missing. Status checks cover files, versions and system tools. The host application must also check its sandbox, execution permissions and Python imports.

## Prepare the inputs

An agent or artist studies the images and authors the source for the selected tool. `./generate` takes approved source, exports a GLB and runs ViewSculpt. It cannot write a modeling script from an image directory alone.

Run the examples from the repository root. Replace `work/images` and the files under `work/` with your own paths.

- Supply at least one square PNG named for its camera position, such as `front.png`. Supported views are `front`, `left`, `back`, `right`, `top` and `bottom`.
- Use the same size (16–2048 pixels per side) and orthographic framing for every image. Use transparent or uniform backgrounds.
- Include all four horizontal views for a silhouette pass or fail result.

Before export, the runner checks the images, source, optional reference GLB, required executables and output paths. Both `model.glb` and `model.viewsculpt.json` must be new files. Scripts can still fail at runtime. Run only trusted code.

### Sculta

```sh
./generate sculta work/images work/model.sculta output/sculta/model.glb
```

Sculta requires Node.js and npm. For a new object, the agent studies the images and writes Sculta-Pipe using the [Sculta instructions](https://github.com/wrong-nebula/sculta) installed at `current/providers/sculta/SKILL.md` under the managed home directory. Use Sculta’s checks and critique during modeling. Pass only the final script to the command above.

### img2threejs

Converting a Three.js factory to GLB requires Node.js, npm and Google Chrome. Follow the [img2threejs agent workflow](https://github.com/img2threejs/img2threejs/blob/fe2b55080d5413cfd7adfa46168e8afca69e493a/SKILL.md) with the local `procedural-generic` profile.

```sh
repo="$PWD"
forge="$repo/integrations/img2threejs/forge.sh"
mkdir -p "$repo/output/img2threejs/model"
cd "$repo/output/img2threejs/model"
cat "$("$forge")/SKILL.md"
"$forge" state.py init --state .img2threejs/state.json --reference "$repo/work/images/front.png" --profile procedural-generic --spec model.json
"$forge" next.py --state .img2threejs/state.json
```

Follow each step from `next.py` through image analysis, specification, materials, factory generation and multi-view review. Record evidence with `state.py mark`. Export only after the agent approves the final factory. This example assumes the generated TypeScript file exports a function called `createModel` that returns a Three.js Object3D.

```sh
"$repo/generate" img2threejs "$repo/work/images" src/createObjectModel.ts createModel "$repo/output/img2threejs/model.glb"
cd "$repo"
```

Run the export from the directory where the factory’s relative texture URLs resolve. Use only trusted code. The exporter uses GLTFExporter for static scenes and loads no network resources. Keep the original TypeScript for interactive behavior or custom shaders. This integration never calls Tripo. Both Sculta and img2threejs require the agent to author the source before export.

### Blender Agent

For image-based modeling, use the repository’s [`$blender-image-to-3d`](.agents/skills/blender-image-to-3d/SKILL.md) skill (Option C). Follow the [Blender modeling and review instructions](integrations/blender/README.md). The agent studies the images, writes a Python script, builds the scene and reviews Cycles Metal renders before choosing a `.blend` file. If you already have an approved scene, export it directly.

```sh
./generate blender work/images work/scene.blend output/blender/model.glb
```

Install Blender separately. This command exports the saved scene and evaluates the GLB. It leaves your open scene untouched and calls no AI services.

## View a GLB

Open [viewer/index.html](viewer/index.html) directly in Chrome. Select **Open GLB** or drop a file into the window. The offline viewer centers the object for display only. ViewSculpt evaluates the GLB in its original coordinate system.

To embed one or more GLBs in an HTML page, run the following command from the repository root. Give each input a distinct filename.

```sh
python viewer/pack.py output/sculta/model.glb -o output/viewer/model.html
```

## Evaluate an existing GLB

```sh
viewsculpt evaluate output/sculta/model.glb --images work/images -o output/sculta/recheck.json
viewsculpt evaluate output/sculta/model.glb
```

The first command compares the model with images. The second reports geometry statistics only. Add `--reference truth.glb` for a comparison at 37°.

Use a fresh GLB filename for each generation run. Automatic reports end in `.viewsculpt.json`. If evaluation fails, the runner exits with code 3 and keeps the GLB. Retry evaluation with a new JSON output path.

## Repository layout

| Path | Contents |
| --- | --- |
| `generate` | Runner that invokes one tool and then the evaluator. |
| `integrations/` | Tool-specific GLB generation and export commands. |
| `src/viewsculpt/` | CLI and API for reading GLBs, rendering with Metal and scoring. |
| `viewer/` | Offline browser viewer for GLBs. |
| `scripts/` | Modeling tool installation and wheel checks. |
| `tests/` | Tests that create their own data in temporary directories. |
| `output/` | User-generated results under `sculta/`, `img2threejs/`, `blender/` and `viewer/`. |
| `.runtime/` | Local tools and caches. |
| `.venv/`, `build/`, `dist/` | Python environment, intermediate build files and release wheels. |
| `.github/workflows/` | Automated checks on macOS. |

## Development

```sh
uv pip install -e '.[dev]'
make check
make test-metal
make test-exporters
make wheel
```

`make check` runs lint and tests that require no GPU. `make test-metal` runs image and GLB comparisons on a Mac with Swift and Metal. `make test-exporters` requires all three modeling tools, Chrome and Blender with Cycles Metal. The tests create simple source files and run each tool separately.

The wheel in `dist/` provides the management CLI, evaluation API and integration resources. The `./generate` runner and [viewer](viewer/README.md) live in the repository. See [architecture and scoring](ARCHITECTURE.md) for details.
