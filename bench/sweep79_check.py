import shutil

from link78_score import reference
from sweep79_cases import c, root, tags

from viewsculpt import Mesh, prepare
from viewsculpt.filament import finish
from viewsculpt.rim_depth import extent, frames

old = root.parent / "link78"
known = ["SheenChair" + s + "-base" for s in ("", "Side", "Reverse", "Yaw")]


def setup():
    for t in known:
        p = root / t
        p.mkdir(exist_ok=True)
        for k in c.names:
            shutil.copy(old / t / (k + ".png"), p)
        shutil.copy(reference(t), p / "truth.glb")
        shutil.copy(old / t / "revised.glb", p / "before.glb")


def check():
    for t in known + tags:
        p = root / t
        vs = prepare({k: p / (k + ".png") for k in c.names}, 192, aligned=True)
        print(t, flush=True)
        for name, b, start, cut, width in frames(vs):
            try:
                print(name, start, cut, width, extent(b, start, cut, width)[0])
            except ValueError as e:
                print(name, str(e))
        if not (p / "before.glb").exists():
            continue
        m = Mesh.load(old / t / "standard.glb" if t in known else p / "before.glb")
        a, info = finish(m, vs)
        print(info, flush=True)
        a.save(p / "trial.glb")


if __name__ == "__main__":
    setup()
    check()
