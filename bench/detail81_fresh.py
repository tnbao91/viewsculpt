import json

from detail81_score import dst, fresh, measure

sheet, rows = measure(list(fresh))
sheet.save(dst / "release/fresh.png")
(dst / "release/fresh.json").write_text(json.dumps(rows, indent=2))
