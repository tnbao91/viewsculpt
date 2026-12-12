"""Feed previous-stage meshes and their registered inputs without reference labels."""

from lamp import lights, policy
from model_audit import DIR, OUT, inputs, names
from plane_cut import propose
from plane_fit import detect
from plane_probe import dest
from warp_batch import cases, out, source
from warp_build import read

from viewsculpt import Mesh, prepare


def sets():
    for case in cases:
        base, src, _, _ = source(case)
        info = read(src / "run.json")["lighting"]
        folder = out.parent / "regular" / case
        with policy(info["separate"], info.get("world_axis")):
            yield (
                case,
                folder / read(folder / "decision.json")["selected"],
                prepare({k: base / (k + ".png") for k in names}, 192, aligned=True),
            )
    for tag in ["panel", "bowl", "pot", "loop", "seal"]:
        folder = out.parent / "objects" / tag / "regular"
        gt = Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
        yield tag, folder / read(folder / "decision.json")["selected"], inputs(gt)
    for tag in ["mug", "tall", "wide"]:
        base = out.parent / "objects" / tag
        build = out.parent / ("new-mug" if tag == "mug" else "final-" + tag)
        yield (
            tag,
            build / "candidate.glb",
            prepare({k: base / (k + ".png") for k in names}, 192, aligned=True),
        )
    for tag in ["radio", "console"]:
        folder = dest / tag
        yield (
            tag,
            folder / "base/candidate.glb",
            prepare({k: folder / (k + ".png") for k in names}, 192, aligned=True),
        )


if __name__ == "__main__":
    for case, path, v in sets():
        m = Mesh.load(path)
        lighting = lights(m, v)
        target, patches = detect(m, v, lighting)
        proposals = [(a.name, p) for a in v for p in propose(m, a, lighting)]
        print(
            case,
            len(patches),
            sum(len(t[0]) for t in patches),
            sorted(set(t[3] for t in patches)),
            proposals,
            flush=True,
        )
