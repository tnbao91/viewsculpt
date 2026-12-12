"""Pair archived and new test scores, without mixing trial meshes into results."""

import csv
import json
from pathlib import Path

import cross65_panel
import numpy as np
from cross65_cases import cases, known, root
from cross65_cases import images as source
from edge49_review import save
from general57 import Mesh, names
from PIL import Image
from rib54_orbit import encode

dst = root / "release"
cases_dir = root / "cases"
cross65_panel.root = cases_dir


def link(d, src):
    if not d.exists():
        d.symlink_to(Path("..") / src.relative_to(root), target_is_directory=True)
    assert d.resolve() == src.resolve()


rows = []
changed = []
native = []
for t in known + list(cases):
    p = root / t if t in cases else root / "replay" / t
    cases_dir.mkdir(exist_ok=True)
    link(cases_dir / t, p)
    data = [
        next(csv.DictReader((p / (k + "-score.csv")).open()))
        for k in ["standard", "final"]
    ]
    a, b = data
    assert b["volume"] == "True" and b["tiny"] == b["pairs"] == "0"
    selected = json.loads((p / "final.json").read_text())["multiview"]
    differs = (p / "standard.glb").read_bytes() != (p / "final.glb").read_bytes()
    assert not differs or bool(selected.get("crossfit", {}).get("accepted")), t
    row = dict(
        tag=t,
        group="new" if t in cases else "archive",
        changed=differs,
        parts_before=a["parts"],
        parts_after=b["parts"],
        method=selected["selected"],
    )
    for k in [
        "novel_depth_mae",
        "novel_xor",
        "novel_normal_deg",
        "novel_iou",
        "input_xor",
    ]:
        row["before_" + k] = float(a[k])
        row[k] = float(b[k])
    rows.append(row)
    if not differs:
        continue
    changed.append(t)
    models = [Mesh.load(p / (k + ".glb")) for k in ["standard", "final"]]
    for j, name in enumerate(names):
        ref = np.asarray(Image.open(source(t)[name]))[:, :, 3] > 127
        old, new = [np.isfinite(m.render(name, len(ref))[0]) ^ ref for m in models]
        assert new.sum() == selected["mask_errors"][j]
        native.append(
            dict(
                tag=t,
                view=name,
                before=old.sum(),
                after=new.sum(),
                fixed=(old & ~new).sum(),
                introduced=(~old & new).sum(),
            )
        )
    print(t, list(row.values())[6:], flush=True)
save(dst / "summary.csv", rows)
save(dst / "native.csv", native)
for group in [rows[:84], rows[84:], rows]:
    print(
        len(group),
        sum(r["changed"] for r in group),
        [round(float(np.mean([r[k] for r in group])), 4) for k in list(rows[0])[6:]],
    )
for k in ["depth_mae", "xor", "normal_deg"]:
    diffs = []
    for t in changed:
        vs = [
            [
                x
                for x in csv.DictReader((cases_dir / t / (m + "-views.csv")).open())
                if x["group"] == "novel"
            ]
            for m in ["standard", "final"]
        ]
        assert len(vs[0]) == len(vs[1]) == 12
        for a, b in zip(*vs):
            assert a["view"] == b["view"]
            diffs.append((float(b[k]) - float(a[k]), t, b["view"]))
    print(k, sum(d < 0 for d, *_ in diffs), sum(d > 0 for d, *_ in diffs), max(diffs))
print(
    "native",
    sum(r["before"] for r in native),
    sum(r["after"] for r in native),
    sum(r["before"] < r["after"] for r in native),
)
print("multipart", [r["tag"] for r in rows if r["parts_after"] != "1"])
tags = (
    ["hold-noisy"]
    + [t for t in changed if t != "hold-noisy" and t not in cases]
    + list(cases)
)
cross65_panel.show(
    [(t, 37) for t in tags if t in changed], "../release/compare.png", "final", 212
)
cross65_panel.show([(t, 37) for t in cases], "../release/transfer.png", "final", 192)
cross65_panel.show(
    [("hold-noisy", a) for a in ["front", 37, 125]],
    "../release/noisy.png",
    "final",
    224,
)
(dst / "tags.json").write_text(json.dumps(tags))
stats = {}
for t in tags:
    p = cases_dir / t
    stats[t] = [
        f"{float(next(csv.DictReader((p / (k + '-score.csv')).open()))['novel_depth_mae']):.2f}"
        for k in ("standard", "final")
    ]
    payload = json.dumps(
        [encode(Mesh.load(p / (k + ".glb"))) for k in ("truth", "standard", "final")],
        separators=(",", ":"),
    )
    (dst / f"orbit-{t}.js").write_text(f'loadMeshes("{t}",{payload})')
    im = Image.new("RGB", (960, 192), "#111e2b")
    for i, k in enumerate(names):
        frame = Image.open(source(t)[k]).resize((192, 192), Image.Resampling.LANCZOS)
        im.paste(frame, (192 * i, 0), frame.getchannel("A"))
    im.save(dst / f"{t}-inputs.png")
s = (root.parent / "rib54/orbit.html").read_text()
s = (
    s.replace("__TAGS__", json.dumps(tags))
    .replace("AUDIT.54", "AUDIT.65")
    .replace("Audit.53", "Audit.64")
    .replace("Audit.54", "Audit.65")
    .replace("GLB .53", "GLB Audit.64")
    .replace("GLB .54", "GLB .65")
    .replace("compare.html", "native.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Lỗi đường bao 5 hướng")
    .replace("shadows.png", "transfer.png")
    .replace("Bóng đổ", "Sáu ca mới")
)
s = s.replace("t+'.glb'", "'../cases/'+t+'/final.glb'").replace(
    "t+'-before.glb'", "'../cases/'+t+'/standard.glb'"
)
s = (
    s.replace("<details>", '<p id="mae"></p><details>')
    .replace("Năm ảnh đầu vào", "Ảnh đầu vào · Trước, trái, sau, phải, trên")
    .replace(
        "function change(){",
        "const scores=" + json.dumps(stats) + ";function change(){",
    )
    .replace(
        "const t=$('model').value",
        "const t=$('model').value; $('mae').textContent='Lỗi độ sâu trung bình ở 12 góc mới · '+scores[t].join(' → ')+' px'",
    )
)
(dst / "orbit.html").write_text(s)
