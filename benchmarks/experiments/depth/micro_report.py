"""Rebuild two audited outputs, check round trip, and render the same cameras."""

import numpy as np
from examples import knight_sheet
from fixtures import OUT, ROOT
from model_audit import names
from polish_clay import run
from signal_audit import dest, target

from audit import plot
from viewsculpt import Mesh


def main():
    base = ROOT / "audit/weighted/trial/weighted-support.glb"
    sources = [
        (base, {k: OUT / "otter" / f"{k}.png" for k in names}, "otter"),
        (OUT / "knight.glb", knight_sheet(), "knight"),
    ]
    for source, inputs, tag in sources:
        folder = dest / "verified" / tag
        report = run(source, inputs, folder, 384)
        print(tag, report.get("triangles"), report.get("skipped"), flush=True)
        assert report["applied"]
        out = Mesh.load(folder / "candidate.glb")
        if tag == "otter":
            previous = Mesh.load(dest / "Regularized.glb")
            assert np.array_equal(out.faces, previous.faces)
            assert np.allclose(out.vertices, previous.vertices, atol=1e-6, rtol=0)
            objects = {
                "Reference": target()[0],
                "Baseline": Mesh.load(base),
                "Original 192 px": out,
                "Native 384 px": Mesh.load(dest / "Smooth.glb"),
            }
            shift, s = [-0.07, 0.375, 0], 1.69
        else:
            objects = {"Old": Mesh.load(source), "Fit": out}
            shift, s = [0, 0.48, 0], 1.9
        plot(
            f"micro/verified/{tag}-zoom.png",
            {
                k: Mesh((v.vertices - np.array(shift)) * s, v.faces)
                for k, v in objects.items()
            },
            ["front", 37, -40],
        )


if __name__ == "__main__":
    main()
