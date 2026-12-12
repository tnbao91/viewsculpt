from pathlib import Path

import cross65_cases as old
import material71_cases as material
import rings68_cases as recent
from arms72_planes import supported
from axis62_run import size
from material71_blind import blind as textured
from rings68_blind import blind

from viewsculpt import prepare


def archive():
    for t in (
        old.known + list(old.cases) + recent.known + list(recent.stress) + list(blind)
    ):
        prev = t in old.known or t in old.cases
        src = old.images if prev else recent.images
        d = old.root / "cases" if prev else recent.root
        yield t, d / t, prepare(src(t), size(t) if prev else 192, aligned=True)
    material.root = Path("audit/material71")
    for t in material.tags + textured:
        yield t, material.root / t, prepare(material.images(t), 192, aligned=True)


if __name__ == "__main__":
    for i, (t, d, vs) in enumerate(archive(), 1):
        support = [
            (k, sign, pos, [max(b - a for a, b in spans) for spans in areas.values()])
            for k in range(3)
            for sign in [-1, 1]
            for pos, areas in supported(vs, k, sign)
        ]
        if support:
            print(t, support, flush=True)
    print(i)
