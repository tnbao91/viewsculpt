"""Run the shadow detector on earlier images without cast shadows."""

from depth55 import cases, root
from depth55 import images as local
from depth55_light import infer
from edge49_review import save
from rib54_review import images, tags

from viewsculpt import prepare

rows = []
for t in tags + ["local-" + k for k in cases]:
    for v in prepare(images(t) if t in tags else local(t[6:]), 192, aligned=True):
        for axis in [0, 1]:
            g = v.rgb.mean(2)
            try:
                depth, s, w = infer(g.T if axis else g, v.mask.T if axis else v.mask)
                print(t, v.name, axis, depth, s, w)
            except (IndexError, ValueError):
                depth = s = w = None
            rows.append(
                dict(tag=t, view=v.name, axis=axis, depth=depth, slope=s, width=w)
            )
save(root / "negatives.csv", rows)
