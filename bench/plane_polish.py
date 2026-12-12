import sys

from lod_repair import decimate, fix
from plane_cut import cut, polish, propose
from plane_eval import Mesh, dest, flat, get, loss, policy, review, samples, verify

if __name__ == "__main__":
    tag = sys.argv[1]
    with policy(False):
        _, v, lighting, gt = get(tag)
        m = Mesh.load(
            dest / (tag + "fine2.glb" if tag == "radio" else tag + "hard2.glb")
        )
        refs = dict(samples(gt))
        base = loss(m, v, lighting)
        expected = verify(m, None)["euler"]
        for p in propose(m, v[0], lighting):
            for i, f in enumerate([1.8, 2.6, 3.25] if p["slope"] else [1.8]):
                depth = p["bevel"] * f
                for j, grid in enumerate([True, False]):
                    try:
                        obj = cut(m, v[0], p, depth, 0, grid=grid)
                        if len(obj.faces) > 80000:
                            obj = fix(decimate(obj, 80000))[0]
                        print(
                            "initial",
                            i,
                            j,
                            len(obj.faces),
                            (base - loss(obj, v, lighting)).round(),
                            flush=True,
                        )
                        key = f"{tag}-polish{i}-{j}"
                        path = dest / (key + ".glb")
                        obj = polish(obj, v, p, v[0])
                        fix(obj, steps=4)[0].save(path)
                        obj = Mesh.load(path)
                        verify(obj, expected)
                    except ValueError as e:
                        print(i, j, str(e)[:70], flush=True)
                        continue
                    gain = base - loss(obj, v, lighting)
                    print(
                        key,
                        depth,
                        gain.round(),
                        review(obj, refs).round(4),
                        flat(obj, refs).round(3),
                        flush=True,
                    )
