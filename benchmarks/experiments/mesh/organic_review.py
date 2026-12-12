"""Audit the installed wheel and compare with the separate research pipeline."""

import csv
import shutil

from body_build import verify
from lod_repair import issues
from organic_data import Mesh, names, np, photo, root, trimesh
from PIL import Image, ImageDraw, ImageFont
from transfer_review import samples

from audit import plot
from viewsculpt.metrics import score

release = root / "release"
tags = ["closed", "bunny", "cow", "bone"]


def run():
    rows = []
    groups = []
    for tag in tags:
        f = root / tag
        gt = Mesh.load(f / "reference.glb")
        refs = dict(samples(gt))
        models = {"Reference": gt}
        for label, path in [
            ("CPU", "wheel-cpu.glb"),
            ("Standard", "verify-standard.glb"),
            ("Support", "verify-support.glb"),
            ("Clay", "final.glb"),
            (
                "Bench",
                ("safe" if tag in ["bunny", "bone"] else "anchor") + "/candidate.glb",
            ),
        ]:
            file = f / path
            obj = Mesh.load(file)
            t = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
            info = issues(obj)[1]
            if label in ("Clay", "Support", "Bench"):
                verify(obj, None)
            print(
                tag,
                label,
                "components",
                t.body_count,
                "Euler",
                t.euler_number,
                info,
                flush=True,
            )
            if label not in ["CPU", "Bench"]:
                models[label] = obj
            for k, obs in samples(obj):
                rows.append(
                    dict(
                        asset=tag,
                        method=label,
                        angle=k,
                        group="input" if k in names else "novel",
                        **score(refs[k], obs),
                    )
                )
            groups.append(
                dict(
                    tag=tag,
                    method=label,
                    faces=len(t.faces),
                    components=t.body_count,
                    euler=t.euler_number,
                    **info,
                    **{
                        k: np.mean([r[k] for r in rows[-12:]])
                        for k in (
                            "iou",
                            "depth_mae",
                            "normal_deg",
                            "detail_corr",
                            "detail_mae",
                        )
                    },
                )
            )
            if label == "Clay":
                assert file.read_bytes() == (f / "clay.glb").read_bytes()
                shutil.copy(file.with_suffix(".json"), release / (tag + ".json"))
                if tag == "closed":
                    shutil.copy(file, release / "stanford-clay.glb")
        plot(f"organic/release/{tag}-masks.png", models, [*names, -45, 37], errors=True)
    for name, data in [("summary", groups), ("scores", rows)]:
        with (release / (name + ".csv")).open("w") as stream:
            w = csv.DictWriter(stream, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
    for label in ("Standard", "Support", "Clay", "Bench"):
        print(
            label,
            np.array(
                [
                    [r[k] for k in ("iou", "depth_mae", "normal_deg", "detail_corr")]
                    for r in groups
                    if r["method"] == label
                ]
            ).mean(0),
            flush=True,
        )
    for layout, cases in [
        ("comparison", [("closed", -45), ("closed", 37), ("closed", 125)]),
        ("controls", [("bunny", -45), ("cow", 37), ("bone", 65)]),
    ]:
        board = Image.new("RGB", (1176, 890), "#1d2531")
        d = ImageDraw.Draw(board)
        for i, label in enumerate(["Reference", "Standard", "Support", "Clay"]):
            d.text(
                (294 * i + 14, 10),
                label,
                font=ImageFont.load_default(size=21),
                fill="#e1f2ff",
            )
            for j, (tag, angle) in enumerate(cases):
                path = (
                    root
                    / tag
                    / [
                        "reference.glb",
                        "verify-standard.glb",
                        "verify-support.glb",
                        "final.glb",
                    ][i]
                )
                obj = Mesh.load(path)
                im = photo(*obj.render(angle, 288))
                pos = (i * 294 + 3, 40 + 269 * j)
                board.paste(im, pos, im)
                d.text(
                    (pos[0] + 6, pos[1] + 6),
                    str(angle) + "°",
                    fill="#8ce7d1",
                    font=ImageFont.load_default(size=15),
                )
        d.text(
            (16, 861),
            "Stanford Bunny   /   Stanford Computer Graphics Laboratory"
            if layout == "comparison"
            else "PyMeshLab sample meshes   /   bunny, cow, bone",
            fill="#c3d2de",
            font=ImageFont.load_default(size=16),
        )
        board.save(release / (layout + ".png"))


if __name__ == "__main__":
    run()
