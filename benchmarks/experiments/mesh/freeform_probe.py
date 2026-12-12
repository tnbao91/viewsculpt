from unittest.mock import patch

from freeform import (
    Mesh,
    inputs,
    np,
    reference,
    review,
    root,
    samples,
    sys,
    trimesh,
    verify,
)
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from viewsculpt import clay, support


def trial(tag):
    ref = reference(tag)
    vs = list(inputs(ref).values())
    refs = dict(samples(ref))
    with patch.object(support, "marching_cubes", wraps=marching_cubes) as mc:
        support.construct_support(vs, 192, {})
        a = mc.call_args.args[0]
    for kind in ["raw", "average", "intersection", "smooth"]:
        field = {
            "raw": a,
            "average": (a + a[::-1]) / 2,
            "intersection": np.minimum(a, a[::-1]),
            "smooth": nd.gaussian_filter(a, 1.3),
        }[kind]
        v, f, *_ = marching_cubes(
            np.copysign(np.maximum(abs(field), 0.002), field), 0, allow_degenerate=False
        )
        tm = trimesh.Trimesh((v.astype(float) - 95.5) / 96, f, process=False)
        if tm.volume < 0:
            tm.invert()
        print(
            kind,
            tm.euler_number,
            tm.body_count,
            tm.is_volume,
            clay.measure(Mesh(tm.vertices, tm.faces), vs),
            review(Mesh(tm.vertices, tm.faces), refs),
            flush=True,
        )
        if kind == "average" and tag == "spot" and tm.body_count == 1:
            m = Mesh(np.asarray(tm.vertices), np.asarray(tm.faces))

            def mirrored(mesh, views, data, **kw):
                rot = np.diag([-1, 1, 1])
                extra = [
                    (
                        rot @ r @ rot,
                        img[:, ::-1],
                        mask[:, ::-1],
                        lit * [-1, 1, 1, 1],
                        dark * [-1, 1, 1, 1],
                    )
                    for r, img, mask, lit, dark in data
                ]
                return deform(mesh, views, data + extra, **kw)

            deform = clay.deform
            with patch.object(clay, "deform", mirrored):
                q, info = clay.select(m, vs)
                obj = Mesh(q, m.faces)
                print(
                    "mirror",
                    info["selected"],
                    clay.measure(obj, vs),
                    review(obj, refs),
                    verify(obj, None),
                    flush=True,
                )
                obj.save(root / f"mirror-{tag}.glb")


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        trial(tag)
