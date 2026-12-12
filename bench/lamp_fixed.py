"""Regression test with the original, uniformly lit image sets."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from clay_five import run
from under_eval import OUT, cases, dest, transfer

if __name__ == "__main__":
    for tag in cases:
        with TemporaryDirectory() as tmp:
            folder = (OUT if tag == "otter" else transfer) / tag
            out = Path(tmp) / "run"
            path = run(folder, out, feet=True, auto_light=True)
            policy = json.loads((out / "run.json").read_text())["lighting"]
            expected = dest / "verified" / tag / "feet.glb"
            print(tag, policy, flush=True)
            assert not policy["separate"]
            assert expected.read_bytes() == path.read_bytes()
            print("MATCH", tag, sha256(path.read_bytes()).hexdigest(), flush=True)
