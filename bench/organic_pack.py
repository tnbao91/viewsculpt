"""Package the wheel and measured outputs, checking the release against the workspace."""

import csv
import hashlib
import json
import shutil
import zipfile

import numpy as np
from body_build import verify
from fixtures import ROOT
from organic_data import Mesh, root

release = root / "release"


def run():
    (wheel,) = release.glob("*.whl")
    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None
        for src in (ROOT / "src/viewsculpt").glob("*"):
            if src.suffix in (".py", ".swift"):
                assert src.read_bytes() == z.read("viewsculpt/" + src.name)
    tags = ["closed", "bunny", "cow", "bone", "loop", "panel", "otter", "seal"]
    rows = list(csv.DictReader((release / "summary.csv").open())) + list(
        csv.DictReader((release / "transfer.csv").open())
    )
    for mode in ("standard", "clay"):
        records = [r for r in rows if r.get("mode", r.get("method")).lower() == mode]
        assert len(records) == 8
        print(
            mode,
            np.mean(
                [
                    [
                        float(r["iou"]),
                        float(r.get("depth_mae", r.get("depth"))),
                        float(r.get("normal_deg", r.get("normal"))),
                        float(r["detail_corr"]),
                    ]
                    for r in records
                ],
                0,
            ),
        )
    for i, tag in enumerate(tags):
        f = root / tag
        if i < 4:
            assert (f / "final.glb").read_bytes() == (f / "clay.glb").read_bytes()
            for k in ["support", "standard"]:
                assert (f / f"r2-{k}.glb").read_bytes() == (
                    f / f"verify-{k}.glb"
                ).read_bytes()
        file = f / ("final.glb" if i < 4 else "clay.glb")
        details = json.loads(file.with_suffix(".json").read_text())
        assert len(details["normal_views"]) == len(details["depth_views"]) == 5
        print(tag, details["initialization"], verify(Mesh.load(file), None))
        shutil.copy(file.with_suffix(".json"), release / (tag + ".json"))
    for k in ("guard.log", "closed.log", "data.log", "first-transfer.csv"):
        shutil.copy(root / k, release)
    for k in ["front", "left", "back", "right", "top"]:
        inputs = release / "stanford-input"
        inputs.mkdir(exist_ok=True)
        shutil.copy(root / "closed" / (k + ".png"), inputs)
    with (release / "SHA256SUMS").open("w") as stream:
        for path in sorted(release.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                stream.write(
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    + "  "
                    + str(path.relative_to(release))
                    + "\n"
                )
    bundle = root / "viewsculpt-organic.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(release.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(release))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None and all(
            z.read(k) == (release / k).read_bytes() for k in z.namelist()
        )
        print(len(z.namelist()), bundle.stat().st_size)


if __name__ == "__main__":
    run()
