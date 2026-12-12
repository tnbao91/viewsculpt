import sys

from light74_cases import c, cases, group, root, slope


def run(mode, targets):
    for t in targets:
        params = dict(shadow_lights=(cases[t.removesuffix("RGB")], *slope))
        if not t.endswith("RGB"):
            params["shadow_opposite"] = root / t / "second.png"
        c.run(mode, [t], **params)


if __name__ == "__main__":
    run("final", sys.argv[1:] or group)
