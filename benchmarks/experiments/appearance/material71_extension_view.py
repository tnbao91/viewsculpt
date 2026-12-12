import csv
import json

from material71_cases import Mesh, root
from rib54_orbit import encode

dst = root / "release"
s = (dst / "orbit.html").read_text()
tags = ["BoomBox-base", "BarramundiFish-base", "Corset-base"]
stats = {}
for t in tags:
    p = root / t
    payload = json.dumps(
        [encode(Mesh.load(p / (k + ".glb"))) for k in ("truth", "final", "extension")],
        separators=(",", ":"),
    )
    (dst / f"ext-{t}.js").write_text(f'loadMeshes("{t}",{payload})')
    stats[t] = [
        f"{float(next(csv.DictReader((p / (k + '-score.csv')).open()))['novel_depth_mae']):.2f}"
        for k in ("final", "extension")
    ]
s = s.replace((dst / "tags.json").read_text(), json.dumps(tags)).replace(
    "orbit-", "ext-"
)
s = (
    s[: s.index("const scores=")]
    + "const scores="
    + json.dumps(stats)
    + s[s.index(";function change()") :]
)
s = (
    s.replace("Audit.71", "Thử nghiệm")
    .replace("Audit.70", "Audit.71")
    .replace("GLB .71", "GLB thử nghiệm")
    .replace("/final.glb", "/extension.glb")
    .replace("/standard.glb", "/final.glb")
    .replace("transfer.png", "detail-test.png")
    .replace("summary.csv", "orbit.html")
    .replace("Kết quả 15 ca", "Về bản .71")
)
(dst / "extension.html").write_text(s)
