"""Test non-shrinking mesh smoothing on textured and plain controls."""


import cross65_finish_panel as panel
import general57_score as score
import light64_materials as mat
from cross65_cases import root

from viewsculpt import Mesh
from viewsculpt.detail import diffusion
from viewsculpt.surface import guard

score.root = root / "finish"
for t in mat.tags:
    p = score.root / t
    p.mkdir(parents=True, exist_ok=True)
    for a, b in [
        ("truth.glb", "truth.glb"),
        ("standard.glb", "final.glb"),
        ("standard-score.csv", "final-score.csv"),
    ]:
        if not (p / a).exists():
            (p / a).symlink_to((mat.dst / t / b).resolve())
    mesh = Mesh.load(p / "standard.glb")
    x = mesh.vertices * 96
    k = diffusion(x, mesh.faces)
    for i in range(1, 37):
        x += 0.76 * (k @ x - x)
        x -= 0.79 * (k @ x - x)
        if i not in [3, 12, 36]:
            continue
        pos, report = guard(mesh.vertices, x / 96, mesh.faces)
        mode = "smooth" + str(i)
        Mesh(pos, mesh.faces).save(p / (mode + ".glb"))
        score.audit(t, mode)
panel.root = score.root
panel.show([(t, 37) for t in mat.tags], "../release/finish.png", "smooth36", 198)
