"""Use the intersection of viewport and render visibility in the active layer."""

import bpy


def visible_objects():
    def visit(layer):
        if (
            layer.exclude
            or layer.hide_viewport
            or layer.collection.hide_viewport
            or layer.collection.hide_render
        ):
            return
        for obj in layer.collection.objects:
            if not obj.hide_render and obj.visible_get():
                yield obj
        for child in layer.children:
            yield from visit(child)

    objects = set(visit(bpy.context.view_layer.layer_collection))
    if not any(obj.type == "MESH" and len(obj.data.polygons) for obj in objects):
        raise ValueError("No mesh with faces visible in both viewport and render")
    return objects
