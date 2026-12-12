"""Use a validated remesh as the local motion anchor for clay optimization."""

from body_build import verify
from inverse import optimize
from inverse_refine import regular
from lod_repair import decimate, fix, validate

from viewsculpt import Mesh
from viewsculpt.surface import guard


def anchored(obj, big, expected):
    records = []
    base = fix(obj, steps=8)[0]
    for smooth, length in [(2, 0.009), (8, 0.012), (16, 0.014), (4, 0.014), (0, None)]:
        row = dict(smooth=smooth, length=length)
        records.append(row)
        try:
            if length is None:
                row["mode"] = "retain original vertices"
                anchor = (
                    decimate(base, 76000, False) if len(base.faces) > 76000 else base
                )
            else:
                anchor = regular(base, smooth, length)
            row["count"] = len(anchor.faces)
            if len(anchor.faces) > 100000:
                row["skipped"] = "dense"
                continue
            anchor, h = fix(anchor, steps=8)
            row["preflight"] = h
            validate(anchor, expected)
            result = optimize(
                anchor,
                big,
                steps=40,
                rate=0.34,
                tether=0.045,
                pooled=True,
                grazing=True,
                edge_weight=550.0,
            )
            pos, log = guard(anchor.vertices, result.vertices, result.faces)
            row["surface"] = log
            out = Mesh(pos, result.faces)
            row["checks"] = verify(out, expected)
            return out, records
        except ValueError as e:
            row["reason"] = str(e)[:180]
    raise ValueError(records)
