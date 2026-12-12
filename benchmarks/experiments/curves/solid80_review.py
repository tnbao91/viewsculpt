from PIL import Image
from solid80 import tags
from solid80_last import last
from solid80_render import cameras
from solid80_score import alltags, csv, dst, json, np, root

data = {}
rows = list(csv.DictReader((dst / "summary.csv").open()))
detail = list(csv.DictReader((dst / "angles.csv").open()))
assert len(rows) == 100 and len(detail) == 1200
links = json.loads((dst / "paths.json").read_text())
with (dst / "masks.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        ["tag", "before", "after", "change", "before_per_view", "after_per_view"]
    )
    for t in alltags:
        a, b = [x for x in rows if x["tag"] == t]
        prof = (
            json.loads((root / t / "ship.json").read_text())
            .get("links", {})
            .get("profile")
        )
        if prof:
            u, v = prof["before"], prof["mask_errors"]
            w.writerow([t, sum(u), sum(v), sum(v) - sum(u), u, v])
            if any(i > j for i, j in zip(v, u)):
                print("mask", t, u, v)
        d = [x for x in detail if x["tag"] == t]
        data[t] = dict(
            links=links[t],
            scores=[
                [
                    round(float(x[k]), 3)
                    for k in ("depth", "iou", "normal", "truth", "actual")
                ]
                for x in [a, b]
            ],
            views=[
                [round(float(r["depth"]), 3) for r in d[i : i + 12]] for i in (0, 12)
            ],
            fit=bool(prof),
        )
        for i in range(12):
            with Image.open(dst / "frames" / f"{t}-{i}.webp") as im:
                assert im.size == (960, 640)
for subset in [
    tags,
    [t for t in alltags if t not in tags and t not in last],
    list(last),
    alltags,
]:
    for table in [rows, detail]:
        keys = ["depth", "iou", "normal"] + (["error"] if table is rows else [])
        z = np.array(
            [[float(r[k]) for k in keys] for r in table if r["tag"] in subset]
        ).reshape(len(subset), 2, -1, len(keys))
        print(
            len(subset),
            z.mean((0, 2)).round(5),
            (z[:, 1] < z[:, 0] - 1e-6).sum((0, 1)),
            (z[:, 1] > z[:, 0] + 1e-6).sum((0, 1)),
        )
print("profiles", sum(r["fit"] for r in data.values()))
(dst / "index.html").write_text(
    (root / "template.html")
    .read_text()
    .replace("__DATA__", json.dumps(data))
    .replace("__ANGLES__", json.dumps(cameras))
)
