"""Validate small relief directly from compact peaks against orthogonal cameras."""

import numpy as np
from part_evidence import evidence
from part_fit import depth, detect, dome, refine


def propose(mesh, views, light):
    front = views[0]
    assert front.name == "front"
    image = front.rgb.mean(2)
    renders = [mesh.render(v.name, 192)[0] for v in views]
    y, x = np.indices(image.shape)
    for peak in detect(image, front.mask, light["front"]):
        if peak[0] > 12:
            break
        if max(peak[3:5]) > 11:
            continue
        p = np.r_[peak[1:], 0.0, 0.0]
        initial = depth(p, views, renders, light)
        if initial is None:
            continue
        _, z, score, *_ = initial
        votes, n = score.sum(0)
        if n < 20 or votes < max(8, 0.08 * n):
            continue
        q = refine(p, z, views, renders, light)
        if max(q[2:5]) > 13 or np.linalg.norm(q[5:7] / q[2:4]) > 0.48:
            continue
        r, shade, _ = dome(x, y, q[:7], light["front"])
        mask = (r < 0.94) & front.mask
        if mask.sum() < 28:
            continue
        error = abs(shade[mask] - image[mask])
        stats = np.array(
            [
                np.median(error),
                np.mean(error < 8),
                np.std(image[mask]),
                np.std(shade[mask]),
                np.corrcoef(shade[mask], image[mask])[0, 1]
                if np.std(image[mask]) > 0 and np.std(shade[mask]) > 0
                else 0,
            ]
        )
        if stats[0] > 4 or stats[1] < 0.65 or min(stats[2:4]) < 4 or stats[-1] < 0.57:
            continue
        rows = evidence(q, views, renders, light)
        if any(
            n >= 20 and err < 4 and c > 3 and edge > 1.5 and corr > 0.3
            for _, n, err, c, edge, corr in rows
        ):
            yield q, stats, rows
