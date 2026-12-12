from link78_trial import Mesh, evaluate, old, root, views

from viewsculpt.crossbar import correct

t = "SheenChair-base"
vs = views(t)
m = Mesh.load(old / t / "revised.glb")
trial, info = correct(m, vs)
print(info)
trial.save(root / "panel.glb")
evaluate(t, trial, vs)
