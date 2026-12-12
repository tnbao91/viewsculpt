import os

from model_audit import names
from research_geometry import reconstruct
from research_maps import predict
from transfer_shapes import dest, tags
from weighted_audit import topology, weighted

from viewsculpt import prepare


def inputs(tag):
    return {k: dest / tag / (k + ".png") for k in names}


def build(tag):
    views = prepare(inputs(tag), 192, aligned=True)
    for v in views:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
        print(tag, v.name, flush=True)
    for kind in ["library", "weighted"]:
        m = (
            reconstruct(views, size=192, model=None, aligned=True).mesh
            if kind == "library"
            else weighted(views, "support")
        )
        print(tag, kind, topology(m), flush=True)
        m.save(dest / tag / (kind + ".glb"))


if __name__ == "__main__":
    for tag in tags:
        build(tag)
