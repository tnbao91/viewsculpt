import json

from detail81_score import dst, measure, sealed

sheet, rows = measure(list(sealed))
sheet.save(dst / "release/sealed.png")
(dst / "release/sealed.json").write_text(json.dumps(rows, indent=2))
