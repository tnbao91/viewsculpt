import cross65_cases as old
import rings68_cases as recent
from axis62_run import size
from rings68_blind import blind

from viewsculpt import Mesh, prepare
from viewsculpt.extremity import repair

total = changed = 0
for t in old.known + list(old.cases) + recent.known + list(recent.stress) + list(blind):
    prev = t in old.known or t in old.cases
    src = old.images if prev else recent.images
    d = old.root / "cases" if prev else recent.root
    m = Mesh.load(d / t / "final.glb")
    views = prepare(src(t), size(t) if prev else 192, aligned=True)
    b, changes = repair(m, views)
    total += 1
    if changes:
        print(t, changes, flush=True)
        changed += 1
print(total, changed)
