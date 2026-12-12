import sys

from rim import process
from rim_trial import Mesh, case, policy, root, verify

if __name__ == "__main__":
    for tag in sys.argv[1:] or [
        "robot",
        "keys",
        "mixed",
        "switches",
        "radio",
        "console",
        "pad",
    ]:
        path, vs, v, p = case(tag)
        with policy(tag == "robot"):
            result = process(
                path,
                vs,
                root / "aligned" / tag,
                verify(Mesh.load(path), None)["euler"],
                (v.name, p),
            )
        print(tag, result, flush=True)
