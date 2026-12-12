import csv

from fusion_report import summarize
from inverse_refine import stages
from lod_repair import issues, validate
from model_audit import DIR, OUT, ROOT, names, photo, tags
from transfer_shapes import dest

from viewsculpt import Mesh, prepare


def control(tag):
    gt = Mesh.load(DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb")
    src = Mesh.load(
        ROOT
        / "audit/weighted"
        / (
            "trial/weighted-support.glb"
            if tag == "otter"
            else tag + "-weighted-support.glb"
        )
    )
    views = prepare(
        {
            k: OUT / tag / f"{k}.png" if tag == "otter" else photo(*gt.render(k, 192))
            for k in names
        },
        384,
        aligned=True,
    )
    euler = validate(src)
    for name in ["start", "shared", "edge"]:
        if name == "start":
            m = src
        else:
            path = dest / f"{tag}-{name}.glb"
            if (
                name == "shared"
                and (ROOT / f"audit/inverse/both-{tag}-five.glb").exists()
            ):
                path = ROOT / f"audit/inverse/both-{tag}-five.glb"
            else:
                m = next(
                    stages(
                        src,
                        views,
                        grazing=True,
                        pooled=True,
                        edge_weight=550 if name == "edge" else 0,
                    )
                )
                m.save(path)
            m = Mesh.load(path)
        validate(m, euler)
        stats = issues(m)[1]
        data = summarize(m, gt)
        print(
            tag,
            name,
            stats,
            round(data["iou"], 4),
            round(data["normal_deg"], 3),
            flush=True,
        )
        yield dict(asset=tag, method=name, **stats, **data)


if __name__ == "__main__":
    with (dest / "controls.csv").open("w") as f:
        writer = None
        for tag in tags:
            for row in control(tag):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
