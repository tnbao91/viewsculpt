from crease_gate import Mesh, load, root


def current(t):
    if t in ("panel", "turned", "blank", "paint"):
        from groove_cases import fixture, out
        from sweep_probe import names, photo

        from viewsculpt import prepare

        ref = fixture(t)
        m = Mesh.load(out / f"crease-{t}.glb")
        if t == "paint":
            from groove_cases import painted

            return ref, painted(ref), m, m
        return (
            ref,
            prepare({k: photo(*ref.render(k, 192)) for k in names}, 192, aligned=True),
            m,
            m,
        )
    ref, vs, base = load(t)
    p = root / f"crease-{t}.glb"
    if not p.exists():
        p = root.parent / "crease" / "release" / f"replay-{t}.glb"
    return ref, vs, base, Mesh.load(p)
