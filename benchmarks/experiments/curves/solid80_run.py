import json

from solid80 import Mesh, old, root, tags, views
from solid80_cases import cases

from viewsculpt.round_profile import refine


def main():
    for t in list(cases) + tags:
        p = root / t if t in cases else old / t
        path = p / ("base.glb" if t in cases else "ship.glb")
        m = Mesh.load(path)
        q, info = refine(m, views(p))
        print(t, info, flush=True)
        out = root / t
        out.mkdir(exist_ok=True)
        if info:
            q.save(out / "after.glb")
        (out / "profile.json").write_text(json.dumps(info))


if __name__ == "__main__":
    main()
