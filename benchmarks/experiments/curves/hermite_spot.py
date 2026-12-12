from arch_cases import folder
from pigment_cases import Mesh, images, shape, verify

import viewsculpt

assert "/hermite/final/isolate/" in viewsculpt.__file__
result = viewsculpt.reconstruct(
    images(shape("spot"), "spot"),
    size=192,
    fusion="clay",
    aligned=True,
    relative_color=True,
)
obj = Mesh.load(result.save(folder.parent / "hermite/hermite-spot.glb"))
print(verify(obj, None))
