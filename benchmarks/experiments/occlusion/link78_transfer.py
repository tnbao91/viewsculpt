import sys

from link78 import root
from link78_run import c, viewsculpt

tests = {
    k + s + "-base": (k, s, a, light_dir)
    for k in ["Lantern", "SheenChair"]
    for s, a, light_dir in [
        ("Reverse", 0, (0.61, -0.43, 0.66)),
        ("Yaw", 18, (-0.53, 0.54, 0.65)),
        ("Side", 90, (-0.53, 0.54, 0.65)),
    ]
}


def build():
    for t, (k, s, a, light_dir) in tests.items():
        c.render(k, folder=root, label=k + s, angle=a, light=light_dir)
    c.root = root
    c.cache(list(tests))


def run():
    c.root = root
    c.edge49_batch.install()
    import viewsculpt.filament as links

    original = links.finish
    for t in tests:

        def capture(m, views):
            m.save(root / t / "standard.glb")
            return original(m, views)

        links.finish = capture
        r = viewsculpt.reconstruct(c.images(t), aligned=True, size=192)
        r.save(root / t / "revised.glb")
        print(t, r.report.get("links"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run()
