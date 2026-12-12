import shutil

from albedo77 import c, tags, viewsculpt
from albedo77_extra import extra
from link78 import old, root

order = ["SheenChair-base", "Lantern-base"] + [
    t for t in tags + list(extra) if t not in ("SheenChair-base", "Lantern-base")
]


def run():
    c.edge49_batch.install()
    print(viewsculpt.__file__, flush=True)
    for t in order:
        p = root / t
        p.mkdir(exist_ok=True)
        src = old / t if t in extra else old.parent / "material71" / t
        for name in c.names:
            shutil.copyfile(src / (name + ".png"), p / (name + ".png"))
        shutil.copyfile(old / t / "revised.glb", p / "standard.glb")
        opts = dict(model=None, check_surface=True) if t in extra else {}
        r = viewsculpt.reconstruct(
            {k: p / (k + ".png") for k in c.names},
            aligned=True,
            size=192,
            estimate_albedo=True,
            **opts,
        )
        r.save(p / "revised.glb")
        print(
            t,
            r.report.get("links"),
            (p / "standard.glb").read_bytes() == (p / "revised.glb").read_bytes(),
            flush=True,
        )


if __name__ == "__main__":
    run()
