from inverse_refine import stages
from lod_repair import issues, validate
from research_geometry import reconstruct
from transfer_build import dest, inputs, tags
from transfer_clean import clean
from transfer_trial import cases

from viewsculpt import Mesh, prepare


def run(tag):
    small = prepare(inputs(tag), 192, aligned=True)
    big = prepare(inputs(tag), 384, aligned=True)
    base, record = clean(Mesh.load(dest / tag / "weighted.glb"), small)
    print(tag, record, flush=True)
    if record["components"] > 1:
        for name, opts in cases.items():
            out = next(stages(base, big, **opts))
            save(tag, name + "-clean", out)
    m = reconstruct(small, size=192, aligned=True, model=None).mesh
    m.save(dest / tag / "cpu.glb")
    try:
        m, notes = clean(m, small)
        print(tag, "cpu", notes, flush=True)
        result = next(stages(m, big, **cases["edge"]))
        save(tag, "cpu-edge", result)
    except ValueError as e:
        print("failed", tag, str(e)[:200], flush=True)


def save(tag, name, m):
    path = dest / tag / (name + ".glb")
    m.save(path)
    obj = Mesh.load(path)
    print(tag, name, validate(obj, 2), issues(obj)[1], flush=True)


if __name__ == "__main__":
    for tag in tags:
        run(tag)
