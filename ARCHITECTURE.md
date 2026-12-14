# ViewSculpt and the GLB modeling tools

```mermaid
flowchart TD
    A0[Prepared images and approved source] --> P0{Valid inputs, tool and paths?}
    P0 -->|No| Stop[Stop before export]
    P0 -->|Yes| U{User selects exactly one tool}
    U -->|Sculta| S[Agent writes Sculta-Pipe → strict CLI and critique]
    U -->|img2threejs| I[Agent analysis → spec → factory → review → GLTFExporter]
    U -->|Blender Agent| P[Agent writes bpy → reviews Metal renders → selects scene.blend → exports GLB]
    P --> F
    S --> F[Final GLB from the selected tool]
    I --> F
    F -->|Export process succeeded| A
    subgraph V[Independent ViewSculpt evaluation]
      A[Read GLB and SHA-256] --> B[Check geometry]
      B --> C{Reference data supplied?}
      C -->|Yes| D[Metal render in original coordinates]
      R[Reference images or reference GLB] --> D
      D --> E[Measure each view and aggregate]
      C -->|No| K[Recheck SHA-256]
      E --> K
      K -->|File unchanged| J[JSON report]
    end
```

## Execution boundaries

- `generate` launches exactly one tool, which the user must choose. There is no default, no parallel run across models and no fallback. If the tool fails or exports no file, the run stops before evaluation. The standalone authoring commands in `integrations/` never call ViewSculpt.
- For Sculta, img2threejs and Blender, the agent owns modeling and review. The export command is for when the author has chosen the final source. The runner does not verify that the user reviewed every pass.
- After the export process exits successfully, `generate` calls `viewsculpt evaluate FILE.glb` with the reference data. If you run a tool directly outside the runner, call the evaluator separately. No background process watches directories.
- `src/viewsculpt/evaluation/observer.py` reads geometry with `process=False`, keeps scene transforms and reads the `doubleSided` flag per primitive. Metal renders back faces only for double-sided primitives and flips their normals on the back side. Texture colors do not affect scoring. The evaluator never recenters, rescales, edits vertices or writes the GLB. If the SHA-256 changes during evaluation, no score is reported. The CLI only creates a new JSON report or prints to stdout.

## Blender Agent

The [Blender workflow](integrations/blender/README.md) separates the modeling session from the export session. The agent reads the separated images, writes a script for the object and checks orthographic renders plus one oblique view. Each review run writes its scene and images to a new directory. Changes based on the agent’s observations happen before export. Both sessions use only objects that are visible in the viewport and renderable in the active view layer, including the state of parent collections. The export session opens only the selected scene and never reruns the modeling script. No connection to the user’s interactive Blender session is required.

## Standalone viewer

`viewer/index.html` opens GLBs from the user’s computer. Orbiting, zooming, wireframe, lighting and slicing affect only the displayed scene. `viewer/pack.py` can embed specific GLBs into an HTML file. Both work independently of the generators and the evaluator.

## Reading the scores

With only a GLB, the evaluator checks finite coordinates, vertex and triangle counts, bounds, area, degenerate faces, and boundary or non-manifold edges (edges shared by more than two faces). Edges are counted by the original vertex indices, so UV seams that split vertices can also produce boundary edges. Without images, `quality` is `null`.

Use square PNGs of the same size, from 16 to 2048 pixels. Images with alpha are preferred. Otherwise the evaluator estimates a uniform background from the image border. The orthographic camera looks from +Z for front, with +Y up and a projection frame from −1 to 1. Differences in scale, angle and position all affect the result.

1. Rendering uses Metal. There is no CPU fallback when Metal is missing. File reading, statistics and orchestration still run on the CPU.
2. For each image, the evaluator measures IoU, extra and missing pixels, and the 95th percentile of the symmetric boundary distance. If the mesh falls outside the frame, IoU is 0 and the boundary error equals the image width. Shading error and detail F1 are also measured when enough data is available. These are indirect indicators of the surface.
3. Front, left, back and right produce `score = 0.75 × mean_iou + 0.25 × min_iou − edge_p95_px / size`. The boundary error is averaged across views. With all four views, `silhouette_passed` requires a mean of at least 0.97 and a minimum of at least 0.95. Top and bottom are reported separately. If views are missing, the score uses the available horizontal views, or the remaining images when there are no horizontal views. The pass status is then `null`.
4. With a reference GLB, `--angles` selects additional comparison angles, 37° by default. The evaluator compares silhouettes, depth and normals on the visible region. With no shared region, it records `no_overlap`. A silhouette score does not prove that the 3D detail is accurate.

## Runtime management

The wheel provides `viewsculpt/manager.py`, which runs on the Python standard library alone. The host application verifies the wheel, chooses a private directory and holds a usage lock while modeling tasks run. Every write operation in the manager takes the `.viewsculpt.lock` lock. Each installation creates a new directory beside the previous one, verifies checksums, smoke-tests the packages and then swaps the relative `current` link with `os.replace`. After activation, the manager removes only previous versions it marked as its own. Work is never written into version directories.

Installation status is independent of geometry scores. One installation can prepare several tools. Each modeling run still uses exactly the selected tool. Blender is external software. The installation provides only the skill and the review and export scripts. Management operations never call an agent, send images or change the host application’s sandbox configuration.
