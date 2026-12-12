from inverse import calibrate
from model_audit import OUT, ROOT, names
from part_fit import detect

from viewsculpt import Mesh, prepare

src = Mesh.load(ROOT / "audit/inverse/cli/trial-3.glb")
views = prepare({k: OUT / "otter" / f"{k}.png" for k in names}, 192, aligned=True)
light = calibrate(src, views, True)[0][-2:]
if __name__ == "__main__":
    for v in views:
        peaks = detect(v.rgb.mean(2), v.mask, light)
        print(v.name, len(peaks), peaks[:10].round(1))
