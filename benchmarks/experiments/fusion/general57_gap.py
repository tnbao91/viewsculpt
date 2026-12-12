import os

from general57 import edge49_batch, images
from research_maps import predict

from viewsculpt import prepare, support
from viewsculpt.multiview import topology

edge49_batch.install()
vs = prepare(images("armadillo"), 192, aligned=True)
for v in vs:
    predict(v, os.environ["VIEWSCULPT_MODEL"])
cover = support.cover
for alpha in [0.25, 0.5, 0.65, 0.75, 0.85, 0.95]:

    def trial(field, inside):
        return field + alpha * (cover(field, inside) - field)

    support.cover = trial
    print(
        alpha,
        topology(*support.construct_support(vs, 192, {}, coverage=True)),
        flush=True,
    )
