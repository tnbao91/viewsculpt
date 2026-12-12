from link78 import views
from link78_score import Mesh, np, reference, root, samples, score
from PIL import Image

from viewsculpt import crossbar

t = "SheenChair-base"
vs = views(t)
m = Mesh.load(root / t / "standard.glb")
gt = list(samples(Mesh.load(reference(t))))[5:]
orig = crossbar.nd.gaussian_filter
out = []
for sigma in [(1.25, 1.7, 1.05), (2.6, 2.3, 1.6), (3.4, 3, 2.2), (4, 3, 2.6)]:

    def smooth(a, s, *args, **kwargs):
        return orig(a, sigma if a.ndim == 3 else s, *args, **kwargs)

    crossbar.nd.gaussian_filter = smooth
    try:
        q, info = crossbar.correct(m, vs)
    except ValueError as exc:
        print(sigma, exc)
        continue
    s = [score(a, b) for (_, a), (_, b) in zip(gt, list(samples(q))[5:])]
    print(
        sigma,
        info["mask_errors"],
        [float(np.mean([a[k] for a in s])) for k in ["depth_mae", "iou", "normal_deg"]],
    )
    z, N = q.render(28, 420)
    out.append(
        np.where(np.isfinite(z), 55 + 175 * np.maximum(N @ [-0.45, 0.54, 0.71], 0), 20)[
            45:195
        ]
    )
Image.fromarray(np.vstack(out).astype("uint8")).save(root / "release/fair.png")
