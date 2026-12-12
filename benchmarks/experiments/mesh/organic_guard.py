import sys

from filter_trial import review
from lod_repair import issues, validate
from organic_data import Mesh, names, root
from research_geometry import reconstruct
from transfer_review import samples

for tag in sys.argv[1:]:
    folder = root / tag
    refs = dict(samples(Mesh.load(folder / "reference.glb")))
    obj = reconstruct(
        {k: folder / (k + ".png") for k in names},
        size=192,
        aligned=True,
        model=None,
        check_surface=True,
    )
    out = obj.save(folder / "checked.glb")
    print(tag, obj.report["surface"], flush=True)
    for path in (folder / "cpu/start.glb", out):
        m = Mesh.load(path)
        print(tag, path.name, validate(m), issues(m)[1], review(m, refs), flush=True)
