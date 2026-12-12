import os

from general57 import edge49_batch, images, root
from general57_score import audit
from research_maps import predict

from viewsculpt import Mesh, prepare
from viewsculpt.contour import project
from viewsculpt.refine import refine
from viewsculpt.support import construct_support
from viewsculpt.surface import guard

edge49_batch.install()
for t in ["horse-up", "armadillo"]:
    vs = prepare(images(t), 192, aligned=True)
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    for expand in [True, False]:
        info = {}
        try:
            v, f = construct_support(vs, 192, bridge=info, coverage=expand, stable=True)
            print(t, expand, info, flush=True)
            v2, _ = refine(v, f, vs, 4, 1.0)
            x, _ = guard(v / 96, v2 / 96, f)
            obj = project(Mesh(x, f), vs, steps=3, passes=7)
            mode = "bridge" + str(int(expand))
            obj.save(root / t / f"{mode}.glb")
            audit(t, mode)
        except ValueError as e:
            print(t, expand, e, flush=True)
