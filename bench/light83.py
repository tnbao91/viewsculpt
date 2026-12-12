"""Direct matched-camera light stress test, independent of mesh generation."""

import json

import numpy as np
from rim82 import Mesh, folder, spec, views
from rim82 import release as prior
from rim82_cases import variants
from rim82_hold import extra
from rim82_sealed import sealed

from viewsculpt.face_detail import recess
from viewsculpt.images import View
from viewsculpt.round_profile import proposals

release = prior.parent.parent / "light83" / "release"
lights = {
    "left": [-0.62, 0.62, 0.48],
    "right": [0.62, 0.62, 0.48],
    "high": [-0.20, 0.86, 0.42],
    "below": [-0.56, -0.65, 0.50],
    "head": [0, 0, 1],
    "side": [0.85, 0.2, 0.32],
}
if __name__ == "__main__":
    truth = {}
    for key in ["pilot", "variants", "hold", "sealed"]:
        truth.update(json.loads((prior / (key + ".json")).read_text()))
    results = {}
    for t in [*spec, *variants, *extra, *sealed]:
        vs = views(folder(t))
        geom = next(proposals([View(v.name, v.rgb * 0, v.mask) for v in vs]), None)
        if geom is None:
            print("unmatched", t)
            continue
        assert geom[0] == "front"
        obj = Mesh.load(folder(t) / "truth.glb")
        normals = [obj.render(v.name, 192)[1] for v in vs]
        results[t] = {}
        for key, light in lights.items():
            images = []
            for v, n in zip(vs, normals):
                rgb = (0.31 + 0.69 * np.clip(n @ light, 0, 1))[..., None] * [
                    182,
                    144,
                    86,
                ]
                images.append(View(v.name, rgb.astype("uint8"), v.mask))
            est = recess(geom[2], images)
            results[t][key] = None if est is None else float(2 * est[1][2] - 2)
    for k in lights:
        cavities = [t for t in results if truth[t]["truth"] > 2]
        detected = [t for t in cavities if results[t][k] is not None]
        false = [t for t in results if t not in cavities and results[t][k] is not None]
        print(
            k,
            len(detected),
            len(cavities),
            false,
            round(
                float(
                    np.mean([abs(truth[t]["truth"] - results[t][k]) for t in detected])
                ),
                3,
            )
            if detected
            else None,
            flush=True,
        )
    (release / "lighting.json").write_text(json.dumps(results, indent=2))
