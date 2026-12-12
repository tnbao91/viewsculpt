"""CPU-only audit of GLBs against registered orthographic input images."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from fixtures import photo
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

from viewsculpt import Mesh, prepare
from viewsculpt.images import ROT


def holes(mask):
    labels, count = nd.label(nd.binary_fill_holes(mask) & ~mask)
    return [
        labels == i for i in range(1, count + 1) if np.count_nonzero(labels == i) >= 12
    ]


def compare_masks(reference, output):
    shared = reference & output
    observed = holes(reference)
    actual = holes(output)
    gaps = []
    for h in observed:
        fraction = (h & output).sum() / h.sum()
        overlap = max(((h & a).sum() / (h | a).sum() for a in actual), default=0.0)
        gaps.append(
            dict(
                area=int(h.sum()),
                filled_fraction=float(fraction),
                best_hole_iou=float(overlap),
            )
        )
    return dict(
        iou=float(shared.sum() / (reference | output).sum()),
        missing=int((reference & ~output).sum()),
        excess=int((output & ~reference).sum()),
        reference_holes=len(observed),
        candidate_holes=len(actual),
        gaps=gaps,
    )


def profiles(front, back, mask):
    depth = front + back[:, ::-1]
    ratios = [[], []]
    for y, m in enumerate(mask):
        idx = np.flatnonzero(m)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        if len(runs) < 3:
            continue
        for k, x in enumerate([runs[0], runs[-1]]):
            if len(x) < 4:
                continue
            d = depth[y, x]
            if np.isfinite(d).any():
                ratios[k].append(float(d.max() / len(x)))
    medians = [float(np.median(a)) if a else None for a in ratios]
    return dict(
        rows=[len(r) for r in ratios], image_left=medians[0], image_right=medians[1]
    )


def review(mesh, views):
    n = len(views[0].mask)
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    parts = trimesh.graph.connected_components(
        tm.face_adjacency, nodes=np.arange(len(tm.faces)), min_len=1
    )
    report = dict(
        watertight=bool(tm.is_watertight),
        consistent_winding=bool(tm.is_winding_consistent),
        components=len(parts),
        euler=int(tm.euler_number),
        views={},
        warnings=[],
    )
    warnings = report["warnings"]
    if not report["watertight"] or not report["consistent_winding"]:
        warnings.append("Check open edges or winding")
    if len(parts) > 1:
        warnings.append("Check disconnected parts")
    for v in views:
        z, _ = mesh.render(v.name, n)
        stats = compare_masks(v.mask, np.isfinite(z))
        report["views"][v.name] = stats
        if stats["reference_holes"] != stats["candidate_holes"] or any(
            h["filled_fraction"] > 0.4 or h["best_hole_iou"] < 0.35
            for h in stats["gaps"]
        ):
            warnings.append(f"{v.name} projected holes differ")
    front = next(v for v in views if v.name == "front")
    ratios = profiles(mesh.render("front", n)[0], mesh.render("back", n)[0], front.mask)
    report["outer_depth_to_width"] = ratios
    if min(ratios["rows"]) >= 4:
        a, b = ratios["image_left"], ratios["image_right"]
        if max(a, b) > 1.5 * min(a, b):
            warnings.append("Inspect outer thickness asymmetry at oblique angles")
    return report


def review_files(paths, views, folder):
    folder.mkdir(exist_ok=True, parents=True)
    n = len(views[0].mask)
    angles = [v.name for v in views] + [37, 125, -45]
    board = Image.new("RGB", (n * len(angles), (n + 32) * (1 + len(paths))), "#1f2730")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=14)
    reports = {}
    for j, v in enumerate(views):
        draw.text((j * n + 6, 8), "Input / " + v.name, font=font)
        board.paste(Image.fromarray(v.rgb), (j * n, 32), Image.fromarray(v.mask))
    for i, path in enumerate(paths, 1):
        mesh = Mesh.load(path)
        reports[str(path)] = review(mesh, views)
        for j, angle in enumerate(angles):
            x, y = j * n, i * (n + 32)
            z, p = mesh.render(angle, n)
            draw.text((x + 6, y + 8), f"{i} / {angle}", font=font)
            layer = photo(z, p)
            board.paste(layer, (x, y + 32), layer)
            if j < len(views):
                ref = views[j].mask
                for missing, color in [
                    (ref & ~np.isfinite(z), "#ff6875"),
                    (~ref & np.isfinite(z), "#34dfed"),
                ]:
                    board.paste(
                        color, (x, y + 32, x + n, y + 32 + n), Image.fromarray(missing)
                    )
    board.save(folder / "review.png")
    (folder / "review.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", nargs="+", type=Path)
    for name in ROT:
        parser.add_argument("--" + name, type=Path, required=name == "front")
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = {k: getattr(args, k) for k in ROT if getattr(args, k)}
    results = review_files(
        args.meshes, prepare(images, args.size, aligned=True), args.output
    )
    for path, report in results.items():
        print(path, report["warnings"])
