---
name: blender-image-to-3d
description: Build or edit a 3D model from one image or several reference views with Blender Python in ViewSculpt. Use when the user chooses Blender Agent, asks for image-to-3D with Blender or wants to continue Option C. To only evaluate a GLB, export an approved scene or use another provider, follow the matching workflow in the README.
---

# Image-to-3D with Blender

Use Option C for a single build. Build multiple options only when the user wants to compare them. Read the [Blender Agent instructions](../../../integrations/blender/README.md#run-on-a-mac) for the review and export commands, which run from the repository root. Use local Python. No MCP or mesh generation service is required.

## Analyze the images and depth

- Open the images before modeling. Identify the main masses, proportions, joints, hidden parts, asymmetry and distinguishing features. Briefly record the dimensions that define the shape and any unverified assumptions in the script or asset notes.
- Use square PNGs with a shared orthographic frame. If you need more margin, keep the aspect ratio and align to the same coordinate system. For perspective images, state the error that perspective introduces. Do not adjust individual cameras to hide shape errors.
- With multiple views, trace the same landmark across images. For a mug handle, for example, take both attachment points from the front, then check the gap and thickness from the side and top. Check what shows from the back. If views conflict, state which view takes priority and why.
- With a single image, estimate the depth of each mass, the contact points and the path of hidden parts. Test those assumptions from both sides, the back and the top. Keep sketches, inferred images and renders outside the reference image directory. Never use an inferred view as measured evidence.

### Map landmarks into Blender

For a square frame of side S and a pixel center (u, v) measured from the top-left corner, let h = 2u/S − 1 and t = 1 − 2v/S. Each view supplies two components of a landmark in Blender. The front faces −Y and height runs along +Z.

| Image | h | t |
| --- | --- | --- |
| front | X | Z |
| back | −X | Z |
| left | −Y | Z |
| right | Y | Z |
| top | X | Y |
| bottom | X | −Y |

Combine only landmarks you can actually see. An extreme point on a silhouette can belong to different parts of the surface in different views.

## Build and review

Write `build(references)` in the asset’s own script. The function receives a dictionary of view names and absolute PNG paths. Model in an empty scene within the −1 to 1 frame. The review tool manages the cameras, lights, scene saving and rendering.

1. Block out the main masses and check proportions, gaps, tilt and center of mass.
2. Build secondary masses with depth. For organic shapes, vary the cross-section along curves and check transitions between masses. For hard-surface objects, cut recesses, lips and panel seams before beveling. Use symmetry only for parts that really are symmetric.
3. Add distinguishing details. Use UVs or surface color for flat markings. For raised details, check anchor points, gaps, intersecting meshes and z-fighting from coincident faces. Keep parts that need separate edits as separate objects. Check that colors, roughness and textures export to glTF.
4. Run the review into a new version directory. Open `review.html` or the individual PNGs. Compare each reference with the render of the same name. Use the oblique view to check protrusions, the sides to check contact, the back to find holes and the top to check thickness. Fix major errors first, render again and recheck views that already looked right.
5. Run `./generate blender` on the exact `scene.blend` you approved. ViewSculpt evaluates only the final GLB. Never use the score to drive a mesh-editing loop. Read the geometry report and state which views have reference images and the limits of the measurements. Deliver the script, scene, previews, GLB and report as the request requires.

The shape analysis, layered modeling and image review follow [arjun988’s Blender Skills](https://github.com/arjun988/blender-skills/blob/7b6c2b12b00c9774d4e504f785db32ce9761f250/.claude/skills/references/reference-image-match.md). View conventions and export follow ViewSculpt.
