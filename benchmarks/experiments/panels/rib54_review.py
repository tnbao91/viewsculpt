"""Inspect both saved outputs. Match unchanged stages exactly and check topology."""

import json
import sys
import time

import edge49_review as review
import rim50_relight
import rim50_review
from fillet53_review import tags as previous
from rib54_panel import meshes
from rib54_run import dst, extra, fresh, images, truth

tags = previous + extra + fresh


def info(t):
    data = json.loads((dst / f"{t}.json").read_text())
    part = data.get("partition", {})
    if part.get("selected"):
        return dict(part, mode="partition")
    p = data.get("fillet", {})
    if p.get("restored") and p.get("selected"):
        return dict(p, mode="fillet")
    return dict(selected=False)


def run(t):
    print(t, flush=True)
    rim50_review.evaluate(
        t, dst, truth, images(t), info(t), 0 if t in ["frame", "radio"] else 2
    )
    rim50_relight.evaluate(t, meshes, dst)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        review.dst = dst
        review.tags = tags
        review.summary()
    elif sys.argv[1] == "watch":
        items = tags[int(sys.argv[2]) :: int(sys.argv[3])]
        end = time.monotonic() + 1500
        while items:
            ready = [
                t
                for t in items
                if (dst / f"{t}.json").exists() and (dst / f"{t}-before.json").exists()
            ]
            for t in ready:
                run(t)
                items.remove(t)
            if not ready:
                time.sleep(3)
            if time.monotonic() > end:
                raise RuntimeError(items)
    else:
        for t in sys.argv[1:]:
            run(t)
