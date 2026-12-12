import os

import numpy as np
from general57 import edge49_batch, images
from research_maps import predict
from scipy import ndimage as nd

from viewsculpt import prepare, support
from viewsculpt.multiview import topology

edge49_batch.install()
cover = support.cover
for t in ["armadillo", "horse-up"]:
    vs = prepare(images(t), 192, aligned=True)
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    for k in [6, 10, 16]:

        def trial(field, inside):
            labels, n = nd.label(field > 0)
            minor = labels == np.argmin(np.bincount(labels.ravel())[1:]) + 1
            reach = nd.gaussian_filter(
                nd.binary_dilation(minor, iterations=k).astype("f"), 1.0
            )
            return field + reach * (cover(field, inside) - field)

        support.cover = trial
        print(
            t,
            k,
            topology(*support.construct_support(vs, 192, {}, coverage=True)),
            flush=True,
        )
