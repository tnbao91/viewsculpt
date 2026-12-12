import cross65_cases as old
import rings68_cases as recent
from axis62_run import size
from material71_cases import images, tags, viewsculpt
from rings68_blind import blind

from viewsculpt.polish import evidence, settings

count = selected = 0
for t in (
    tags
    + old.known
    + list(old.cases)
    + recent.known
    + list(recent.stress)
    + list(blind)
):
    first = t in tags
    is_old = t in old.known or t in old.cases
    src = images if first else old.images if is_old else recent.images
    vs = viewsculpt.prepare(src(t), size(t) if is_old else 192, aligned=True)
    c, d = evidence(vs)
    count += int(not first)
    active = settings(vs) is not None
    selected += int(active and not first)
    if first or active:
        print(t, active, round(c, 3), round(d, 3), flush=True)
print(count, selected)
