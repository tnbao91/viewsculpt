import json
import os
import sys
import time

from general57 import edge49_batch, images, root, tags
from general57_score import audit
from research_maps import predict

from viewsculpt import Mesh, prepare
from viewsculpt.refine import refine
from viewsculpt.support import construct_support
from viewsculpt.surface import guard


def trial(t, mode):
    vs = prepare(images(t), 192, aligned=True)
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    v, f = construct_support(vs, 192, {}, coverage=True)
    x, hist = refine(v, f, vs, 4, 1.0)
    x, info = guard(v / 96, x / 96, f)
    obj = Mesh(x, f)
    obj.save(root / t / f"{mode}.glb")
    (root / t / f"{mode}.json").write_text(json.dumps(dict(trace=hist, surface=info)))
    audit(t, mode)


if __name__ == "__main__":
    edge49_batch.install()
    mode = sys.argv[1]
    end = time.monotonic() + 1100
    for t in tags[int(sys.argv[2]) :: 3] if len(sys.argv) == 3 else sys.argv[2:]:
        while not (root / t / "standard.glb").exists():
            if time.monotonic() > end:
                raise TimeoutError(t)
            time.sleep(2)
        try:
            trial(t, mode)
        except ValueError as e:
            print(t, e, flush=True)
