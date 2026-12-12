from transfer_review import dest, run, tags

from audit import plot
from viewsculpt import Mesh


def get(tag, name):
    folder = dest / tag
    if (folder / (name + "-clean.glb")).exists():
        name += "-clean"
    return Mesh.load(folder / (name + ".glb"))


if __name__ == "__main__":
    for tag in tags:
        folder = dest / tag
        for name in ["shared", "edge"]:
            get(tag, name).save(folder / ("valid-" + name + ".glb"))
        get(tag, "detail/parts/full").save(folder / "analytic.glb")
    run(
        [
            "library",
            "cpu",
            "cpu-edge",
            "valid-shared",
            "valid-edge",
            "analytic",
            "enhanced",
        ],
        "compare",
    )
    for label, angle in [("review", -45), ("side", 125), ("input", "front")]:
        plot(
            "transfer/" + label + ".png",
            {tag: get(tag, "truth") for tag in tags},
            [angle],
        )
