import numpy as np
from topo_probe import inputs

from viewsculpt.branches import proposal


def reflected(vs):
    for v in vs:
        if v.name in ["front", "back", "top"]:
            a = v.mask
            yield np.sum(a & a[:, ::-1]) / np.sum(a | a[:, ::-1])


if __name__ == "__main__":
    for tag in "bunny closed cow bone loop otter seal panel".split():
        vs = inputs(tag)
        print(tag, proposal(vs), np.round(list(reflected(vs)), 5))
