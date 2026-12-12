import json

from detail81_score import blind, dst, measure

sheet, rows = measure(list(blind))
sheet.save(dst / "release/blind.png")
(dst / "release/blind.json").write_text(json.dumps(rows, indent=2))
