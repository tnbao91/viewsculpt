import base64
import gzip
import json
from pathlib import Path

d = Path(__file__).resolve().parent
root = d.parents[1] / "output/results"
models = {
    "Tấm nổi · 1 ảnh": "panel/one",
    "Tấm nổi · 3 ảnh": "panel/three",
    "Tấm nổi · Mẫu gốc": "panel/truth",
    "Đĩa · 1 ảnh": "seal/one",
    "Vòng · 3 ảnh": "loop/three",
    "Bát · 1 ảnh": "bowl/one",
    "Rái cá · 3 ảnh": "otter/three",
    "Nhân vật · 3 ảnh": "knight",
    "Rái cá màu · 1 ảnh": "color",
}
assets = {
    k: base64.b64encode(
        gzip.compress((root / (f + ".glb")).read_bytes(), compresslevel=2, mtime=0)
    ).decode()
    for k, f in models.items()
}
(root.parent / "exports").mkdir(parents=True, exist_ok=True)
(root.parent / "exports/viewer.html").write_text(
    (d / "page.html")
    .read_text()
    .replace("__MODELS__", json.dumps(assets))
    .replace("__JS__", (d / "bundle.js").read_text().replace("</script", "<\\/script"))
)
