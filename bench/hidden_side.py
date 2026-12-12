"""Evaluate alternative radial estimates on the diagnostic set only."""

import inspect
import sys

import numpy as np
from freeform import review, samples
from hidden_score import Mesh, distances, root, truth
from transfer_review import names

from viewsculpt import inner
from viewsculpt.images import View


def variants(mode):
    code = inspect.getsource(inner.displacement).replace(
        "        excess =",
        """        radial = []
        for signs in ([-1,1,1],[1,1,-1]):
            side=tree.intersect_ray_first(v,f,center,direction*signs)[1]
            radial.append(np.where(np.isfinite(side),side,hit))
        hit=METHOD
        excess =""".replace("METHOD", mode),
    )
    scope = vars(inner).copy()
    exec(code, scope)
    return scope["displacement"]


options = {
    "base": inner.displacement,
    "low": variants("np.minimum(hit,np.minimum(*radial))"),
    "avg": variants("np.minimum(hit,np.mean(radial,axis=0))"),
    "median": variants("np.median([hit,*radial],axis=0)"),
}
for tag in sys.argv[1:]:
    m = Mesh.load(root / f"{tag}-0.glb")
    ref = truth(tag)
    refs = dict(samples(ref))
    vs = [View(k, None, np.isfinite(refs[k][0])) for k in names]
    data = np.load(root / f"{tag}.npz")
    p = data["p"][~data["s"]]
    for key, op in options.items():
        inner.displacement = op
        try:
            b, report = inner.refine(m, vs)
            d = distances(b, p)
            print(
                tag,
                key,
                d.mean().round(5),
                np.percentile(d, 95).round(5),
                review(b, refs)[:3].round(5),
                flush=True,
            )
        except ValueError as exc:
            print(tag, key, exc, flush=True)
