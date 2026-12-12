"""Regenerate all five observations after rotating the source mesh."""

import sys

from body_build import verify
from filter_trial import review
from research_geometry import reconstruct
from scipy.spatial.transform import Rotation
from topo_probe import Mesh, names, photo, root
from transfer_review import samples

import viewsculpt
from audit import plot

out = root.parent / "occlusion/release"
m = Mesh.load(root / "bunny/reference.glb")
for yaw in [30, 60]:
    ref = Mesh(
        m.vertices @ Rotation.from_euler("y", yaw, degrees=True).as_matrix().T, m.faces
    )
    refs = dict(samples(ref))
    if sys.argv[1] == "compare":
        models = {"Reference": ref}
        for ver in ["topology", "occlusion"]:
            mesh = Mesh.load(out / f"{ver}-{yaw}.glb")
            print(ver, yaw, verify(mesh, None), review(mesh, refs), flush=True)
            models[ver] = mesh
        plot(f"occlusion/release/rotate-{yaw}.png", models, [-45, 37, 125], True)
    else:
        ver = sys.argv[1]
        assert f"/{ver}/isolate/" in viewsculpt.__file__
        images = {k: photo(*ref.render(k, 192)) for k in names}
        result = reconstruct(images, size=192, aligned=True, fusion="clay")
        print(
            result.save(out / f"{ver}-{yaw}.glb"),
            result.report["comparison"],
            flush=True,
        )
