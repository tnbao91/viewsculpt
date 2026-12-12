import csv
import sys

from slit_cases import dest, root, scene
from tube_cases import Mesh, review, samples, verify

import viewsculpt


def cases(part):
    for angle in [0, 24, 60, 95, 152]:
        for kind in ["gap", "plain", "paint", "white", "red", "ink", "shadow"]:
            yield kind, angle, True, "dev"
    for angle in [18, 47, 112, 214]:
        for kind in ["gap", "plain", "contrast", "grey", "shadow", "paint"]:
            yield kind, angle, False, "new"
        for kind in ["gap", "contrast", "grey"]:
            yield kind, angle, True, "new"


def run(idx, total):
    with (root / f"check-{idx}.csv").open("w") as out:
        keys = "set kind angle aa expected_euler euler status iou depth normal reason".split()
        w = csv.DictWriter(out, fieldnames=keys)
        w.writeheader()
        for k, (kind, angle, aa, group) in enumerate(cases(idx)):
            if k % total != idx:
                continue
            obj, images = scene(kind, angle, aa)
            expected = 2 if kind == "gap" else 0
            row = dict(
                set=group, kind=kind, angle=angle, aa=int(aa), expected_euler=expected
            )
            try:
                r = viewsculpt.reconstruct(
                    images, aligned=True, fusion="sweep", size=192, model=None
                )
            except ValueError as exc:
                row.update(status="rejected", reason=str(exc))
            else:
                key = f"{kind}-{angle}" + ("" if aa else "-hard")
                m = Mesh.load(r.save(dest / f"cpu-{key}.glb"))
                e = verify(m, None)["euler"]
                assert e == r.report["sweep"]["euler"]
                a = review(m, dict(samples(obj)))
                row.update(
                    euler=e,
                    status="correct" if e == expected else "wrong",
                    iou=a[0],
                    depth=a[1],
                    normal=a[2],
                )
            w.writerow(row)
            out.flush()
            print(k, kind, angle, aa, row["status"], row.get("reason", ""), flush=True)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
