"""Opaque image colors in glTF's linear vertex color space."""

import numpy as np

_TAG = "viewsculpt_srgb16"
_x = np.arange(256) / 255
_LINEAR = np.rint(
    65535 * np.where(_x <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4)
).astype("<u2")


def export(obj, *, unlit=True):
    from trimesh.exchange.gltf import export_glb

    def convert(buffers, tree):
        mesh = tree["meshes"][0]
        prim = mesh["primitives"][0]
        acc = list(tree["accessors"].values())[prim["attributes"]["COLOR_0"]]
        key = list(buffers)[acc["bufferView"]]
        rgba = np.frombuffer(buffers[key], np.uint8).reshape(acc["count"], 4)
        if not np.all(rgba[:, 3] == 255):
            raise ValueError("Unlit export requires opaque colors")
        buffers[key] = _LINEAR[rgba].tobytes()
        acc.update(componentType=5123, normalized=True)
        for field in ("min", "max"):
            acc.pop(field, None)
        mesh.setdefault("extras", {})[_TAG] = True
        if not unlit:
            tree["materials"] = [
                {
                    "pbrMetallicRoughness": {
                        "metallicFactor": 0.0,
                        "roughnessFactor": 1.0,
                    }
                }
            ]
            prim["material"] = 0
            return
        ext = "KHR_materials_unlit"
        tree["extensionsUsed"] = [ext]
        tree["materials"] = [
            {"extensions": {ext: {}}, "pbrMetallicRoughness": {"metallicFactor": 0.0}}
        ]
        prim["material"] = 0

    return export_glb(obj, buffer_postprocessor=convert)


def colors(obj, path):
    if obj.metadata.get(_TAG):
        import trimesh

        # Flattening a scene drops the color attribute from textured visuals.
        scene = trimesh.load(str(path), force="scene", process=False)
        obj = next(iter(scene.geometry.values()))
        raw = np.asarray(obj.visual.vertex_attributes["color"])[:, :3]
        return np.searchsorted(_LINEAR, raw).clip(0, 255).astype(np.uint8)
    if obj.visual.kind == "vertex":
        return np.asarray(obj.visual.vertex_colors)[:, :3]
