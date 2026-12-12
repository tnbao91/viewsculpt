"""Evaluate lighting-profile proposals separately from .63 selection."""

from pathlib import Path

import cues63_trial_panel as cues63_panel
from axis62_run import edge49_batch, score
from cues63_cases import cases, images, root
from cues63_profile import profile
from research_maps import predict

from viewsculpt import Mesh, axes, prepare, seams
from viewsculpt.contour import errors, project
from viewsculpt.correspondence import agreement
from viewsculpt.multiview import topology
from viewsculpt.surface import guard

edge49_batch.install()
seams.split = profile
score.root = root / "research"
cues63_panel.root = score.root
picked = []
for t in list(cases)[:6]:
    vs = prepare(images(t), 192, aligned=True)
    for v in vs:
        predict(v, None)
    p = score.root / t
    p.mkdir(exist_ok=True, parents=True)
    for new, src in [
        ("truth.glb", "truth.glb"),
        ("standard.glb", "final.glb"),
        ("standard-score.csv", "final-score.csv"),
    ]:
        if not (p / new).exists():
            (p / new).symlink_to(Path("../..") / t / src)
    info = {}
    try:
        trial = axes.fit(vs, info, occluded=True)
        assert topology(trial.vertices, trial.faces) == (1, 0)
        for i in range(3):
            trial = project(trial, vs, steps=4, passes=6)
        before = agreement(Mesh.load(p / "standard.glb"), vs)
        after = agreement(trial, vs)
        print(
            t,
            info,
            [int(a.sum()) for a in errors(trial, vs)],
            before,
            after,
            flush=True,
        )
        guard(trial.vertices, trial.vertices, trial.faces)
        trial.save(p / "final.glb")
        score.audit(t, "final")
        picked.append((t, 37))
    except ValueError as exc:
        print(t, exc, flush=True)
if picked:
    cues63_panel.show(picked, "../release/profile.png", "final", 192)
