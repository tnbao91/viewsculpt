"""Fresh, image-only replay. Reject any mismatch with the reviewed geometry."""

from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from clay_five import run
from model_audit import OUT, names
from transfer_shapes import dest, tags


def main():
    for tag in [*tags, "robot", "otter"]:
        src = OUT / tag if tag == "otter" else dest / tag
        with TemporaryDirectory() as d:
            folder = Path(d)
            for k in names:
                copyfile(src / (k + ".png"), folder / (k + ".png"))
            result = run(folder, folder / "build")
            expected = (
                dest
                / "verified"
                / ("otter-exposure" if tag == "otter" else tag)
                / "candidate.glb"
            )
            if result.read_bytes() != expected.read_bytes():
                raise RuntimeError(f"Unstable GLB for {tag}")
            print("MATCH", tag, sha256(result.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
