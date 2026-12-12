import sys
import time

from general57 import images, root, tags
from general57_score import audit

from viewsculpt import Mesh, prepare
from viewsculpt.clay import dominant
from viewsculpt.contour import project

if __name__ == "__main__":
    end = time.monotonic() + 900
    for t in tags[int(sys.argv[1]) :: 3]:
        d = root / t
        while not (d / "cover-score.csv").exists():
            if time.monotonic() > end:
                raise TimeoutError(t)
            time.sleep(1)
        vs = prepare(images(t), 192, aligned=True)
        m = Mesh.load(d / "cover.glb")
        try:
            m, info = dominant(m, vs)
            print(t, info, flush=True)
        except ValueError:
            pass
        try:
            obj = project(m, vs, steps=3, passes=7)
            obj.save(d / "project.glb")
            audit(t, "project")
        except ValueError as e:
            print(t, e, flush=True)
