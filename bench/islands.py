from unittest.mock import patch

from freeform import (
    inputs,
    np,
    reference,
    sys,
    trimesh,
)
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from viewsculpt import support


def field(vs):
    with patch.object(support, "marching_cubes", wraps=marching_cubes) as mc:
        support.construct_support(vs, 192, {})
        return mc.call_args.args[0]


def inspect(a):
    solid = a > 0
    labels, count = nd.label(solid)
    print("components", count)
    for k in np.argsort(np.bincount(labels.ravel())[1:])[::-1][:10] + 1:
        q = labels == k
        i = np.argwhere(q)
        print(
            k,
            len(i),
            i.min(0),
            i.max(0),
            [np.sum(q.any(j) & ~(solid & ~q).any(j)) for j in range(3)],
            flush=True,
        )
    for sigma in [0, 0.65, 1.0, 1.5, 2]:
        b = nd.gaussian_filter(a, sigma)
        v, f, *_ = marching_cubes(b, 0, allow_degenerate=False)
        tm = trimesh.Trimesh(v, f, process=False)
        print(
            sigma,
            tm.body_count,
            tm.euler_number,
            [
                (len(t.faces), t.euler_number)
                for t in sorted(
                    tm.split(only_watertight=False), key=lambda t: -len(t.faces)
                )[:7]
            ],
            flush=True,
        )


if __name__ == "__main__":
    ref = reference(sys.argv[1])
    vs = list(inputs(ref).values())
    inspect(field(vs))
